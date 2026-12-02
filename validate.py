"""
Проверка синтетического набора: признаки только из прошлого, разбиение по времени,
обучение на метках, известных на дату среза, оценка на полной истине.
Цель: убедиться, что задача решаема, но не тривиальна, и что генератор не оставил утечек.

Оценка двумя способами: одно разбиение (обучение дни 1–30, проверка 61–90) и prequential-валидация
(--folds блоков по 7 дней в конце периода).

Запуск:  python validate.py --data data               # с признаками сети получателей и мерчантов (FR-49)
         python validate.py --data data --no-network  # базовый вариант без них
"""
import argparse
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score


def features(tx, clients, watchlist, aux, labels=None, longterm=True):
    tx = tx.sort_values("ts").reset_index(drop=True)
    tx = tx.merge(clients[["client_id", "home_city", "segment", "age_band", "tenure_days"]], on="client_id", how="left")
    f = pd.DataFrame(index=tx.index)
    f["amount"] = tx["amount_kzt"]
    f["log_amount"] = np.log1p(tx["amount_kzt"])
    g = tx.groupby("client_id")
    n_prev = g.cumcount()
    f["n_prev_tx"] = n_prev
    csum = g["amount_kzt"].transform(lambda s: np.log1p(s).cumsum().shift())
    f["amount_vs_client_mean"] = f["log_amount"] - (csum / n_prev.replace(0, np.nan))
    f["hour"] = tx["ts"].dt.hour
    f["night"] = f["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    for c in ["tx_type", "channel", "segment", "age_band", "mcc_group"]:
        f[c] = tx[c].astype("category")
    f["tenure_days"] = tx["tenure_days"]
    f["call_active"] = tx["call_active"].astype(int)
    f["foreign_ip"] = (tx["ip_country"].notna() & (tx["ip_country"] != "KZ")).astype(int)
    f["foreign_merchant"] = (tx["merchant_country"].notna() & (tx["merchant_country"] != "KZ")).astype(int)
    f["away_from_home"] = (tx["city"].notna() & (tx["city"] != tx["home_city"]) & tx["channel"].isin(["pos", "atm"])).astype(int)

    has_rec = tx["recipient_id"].notna()
    f["new_recipient"] = (has_rec & (tx.groupby(["client_id", "recipient_id"], dropna=False).cumcount() == 0)).astype(int)
    has_dev = tx["device_id"].notna()
    remote_prev = has_dev.astype(int).groupby(tx["client_id"]).cumsum() - has_dev.astype(int)
    first_dev = tx.groupby(["client_id", "device_id"], dropna=False).cumcount() == 0
    f["new_device"] = (has_dev & first_dev & (remote_prev > 0)).astype(int)

    # число разных клиентов на устройстве к моменту операции (общие устройства дропперов)
    d = tx.loc[has_dev, ["client_id", "device_id"]]
    first_pair = ~d.duplicated(["device_id", "client_id"])
    f.loc[has_dev, "device_clients_so_far"] = first_pair.astype(int).groupby(d["device_id"]).cumsum()
    f["device_clients_so_far"] = f["device_clients_so_far"].fillna(0)

    # скорость: операций и сумма клиента за последний час
    srt = tx.sort_values(["client_id", "ts"], kind="stable")
    roll = srt.set_index("ts").groupby("client_id")["amount_kzt"].rolling("1h")
    f.loc[srt.index, "cnt_1h"] = roll.count().values
    f.loc[srt.index, "sum_1h"] = roll.sum().values

    # входящие переводы получателю за 24 часа (признак дроппера)
    r = tx.loc[has_rec, ["ts", "recipient_id"]].copy()
    r["one"] = 1
    r_sorted = r.sort_values(["recipient_id", "ts"], kind="stable")
    cnt = r_sorted.set_index("ts").groupby("recipient_id")["one"].rolling("24h").sum().values
    r_sorted["rec_in_24h"] = cnt
    f["recipient_in_24h"] = 0.0
    f.loc[r_sorted.index, "recipient_in_24h"] = r_sorted["rec_in_24h"].values

    # получатель или мерчант в списке на момент операции
    wl = watchlist[["subject_id", "listed_ts"]]
    subj = tx["recipient_id"].fillna(tx["merchant_id"])
    m = pd.DataFrame({"subject_id": subj, "ts": tx["ts"]}).merge(wl, on="subject_id", how="left")
    f["recipient_listed"] = (m["listed_ts"].notna() & (m["listed_ts"] < m["ts"])).astype(int).values

    # телеметрия приложения (FR-43)
    f["screen_sharing"] = tx["screen_sharing"].astype(int)
    f["remote_access_app"] = tx["remote_access_app"].astype(int)

    # события из дополнительных источников, только из прошлого
    def asof(events, value_col, tol, exclude_exact=False):
        left = tx[["ts", "client_id"]].reset_index().sort_values("ts")
        left["ts"] = left["ts"].astype("datetime64[ns]")
        right = events[["ts", "client_id", value_col]].sort_values("ts")
        right["ts"] = right["ts"].astype("datetime64[ns]")
        out = pd.merge_asof(left, right.rename(columns={"ts": "ev_ts"}), left_on="ts", right_on="ev_ts", by="client_id",
                            direction="backward", tolerance=tol, allow_exact_matches=not exclude_exact)
        return out.set_index("index").sort_index()

    sim = aux["sim_events"].assign(one=1)
    f["sim_swap_24h"] = asof(sim, "one", pd.Timedelta(hours=24))["one"].fillna(0).values                       # FR-42
    loans = tx.loc[tx["tx_type"] == "loan_disbursement", ["ts", "client_id"]].assign(loan=1)
    lj = asof(loans, "loan", pd.Timedelta(hours=24), exclude_exact=True)
    f["min_since_loan"] = ((lj["ts"] - lj["ev_ts"]).dt.total_seconds() / 60).values                             # FR-41
    bio = aux["biometric_checks"]
    f["liveness_last_1h"] = asof(bio, "liveness_score", pd.Timedelta(hours=1))["liveness_score"].values       # FR-44

    # банкомат: новый для клиента терминал (FR-38)
    has_t = tx["terminal_id"].notna()
    atm_prev = has_t.astype(int).groupby(tx["client_id"]).cumsum() - has_t.astype(int)
    first_t = tx.groupby(["client_id", "terminal_id"], dropna=False).cumcount() == 0
    f["new_terminal"] = (has_t & first_t & (atm_prev > 0)).astype(int)

    # мерчант: всплеск плательщиков за 24 часа (подмена QR, FR-49)
    has_m = tx["merchant_id"].notna()
    ms = tx.loc[has_m, ["ts", "merchant_id"]].assign(one=1).sort_values(["merchant_id", "ts"], kind="stable")
    ms["m24"] = ms.set_index("ts").groupby("merchant_id")["one"].rolling("24h").sum().values
    f["merchant_in_24h"] = 0.0
    f.loc[ms.index, "merchant_in_24h"] = ms["m24"].values
    first_m = ~tx.loc[has_m].duplicated("merchant_id")
    f["merchant_first_seen"] = 0
    f.loc[first_m[first_m].index, "merchant_first_seen"] = 1

    # переводы новым получателям за 30 дней (лжеинвестиции)
    nr = pd.DataFrame({"ts": tx["ts"], "client_id": tx["client_id"], "nr": f["new_recipient"]})
    nrs = nr.sort_values(["client_id", "ts"], kind="stable")
    nrs["nr30"] = nrs.set_index("ts").groupby("client_id")["nr"].rolling("30D").sum().values
    f["new_recipients_30d"] = 0.0
    f.loc[nrs.index, "new_recipients_30d"] = nrs["nr30"].values
    if labels is not None:
        network_features(tx, f, clients, labels)
    if longterm:
        longterm_features(tx, f)
    return tx, f


def longterm_features(tx, f, win="14D"):
    """Признаки растянутых схем (лжеинвестиции): серия растущих переводов и платежей на инвестплатформы.
    Окно 14 дней: шаги схемы идут раз в 2–8 дней; более длинное окно хуже заполнено в начале периода."""
    out = (tx["tx_type"] == "p2p_phone") | (tx["mcc_group"] == "investment")
    o = tx.loc[out, ["client_id", "ts", "amount_kzt"]].copy()
    o["inv"] = (tx.loc[out, "mcc_group"] == "investment").astype(int)
    o["inv_foreign"] = (o["inv"] == 1) & tx.loc[out, "merchant_country"].notna() & (tx.loc[out, "merchant_country"] != "KZ")
    o["inv_foreign"] = o["inv_foreign"].astype(int)

    # рост суммы к предыдущему исходящему переводу клиента и длина серии роста (шаг больше 20%)
    prev = o.groupby("client_id")["amount_kzt"].shift()
    ratio = o["amount_kzt"] / prev
    up = (ratio > 1.2).astype(int)
    run_id = (up == 0).astype(int).groupby(o["client_id"]).cumsum()
    streak = up.groupby([o["client_id"], run_id]).cumsum()
    gap_days = (o["ts"] - o.groupby("client_id")["ts"].shift()).dt.total_seconds() / 86400
    f["out_growth"] = np.nan
    f.loc[o.index, "out_growth"] = np.log(ratio).values
    f["out_up_streak"] = 0.0
    f.loc[o.index, "out_up_streak"] = streak.values
    f["out_gap_days"] = np.nan
    f.loc[o.index, "out_gap_days"] = gap_days.values

    # объём исходящих переводов и платежей на инвестплатформы за окно
    os_ = o.sort_values(["client_id", "ts"], kind="stable")
    g = os_.set_index("ts").groupby("client_id")
    for col, src in [("out_sum_14d", "amount_kzt"), ("inv_cnt_14d", "inv"), ("inv_foreign_14d", "inv_foreign")]:
        f[col] = 0.0
        f.loc[os_.index, col] = g[src].rolling(win).sum().values


def network_features(tx, f, clients, labels):
    """Признаки сети получателей и мерчантов (ТЗ FR-49). Только из прошлого.
    Субъект: получатель перевода или мерчант; переводы самому себе не считаются."""
    subj = tx["recipient_id"].fillna(tx["merchant_id"]).where(tx["tx_type"] != "transfer_own")
    has = subj.notna()
    s = pd.DataFrame({"ts": tx["ts"], "subj": subj, "client_id": tx["client_id"]})[has]

    # Счётчики только по скользящим окнам: накопительные счётчики с начала периода растут со временем,
    # и в тесте их значения больше, чем при обучении (сдвиг распределения, а не сигнал).
    # Плательщик «новый в окне», если не платил этому субъекту за предыдущие 7 дней.
    prev = s.groupby(["subj", "client_id"])["ts"].shift()
    new_pair = (prev.isna() | ((s["ts"] - prev) > pd.Timedelta(days=7))).astype(int)
    ss = s.assign(np_=new_pair, one=1).sort_values(["subj", "ts"], kind="stable")
    gs = ss.set_index("ts").groupby("subj")
    for win, sfx in [("24h", "24h"), ("7D", "7d")]:
        payers = gs["np_"].rolling(win).sum().values
        cnt = gs["one"].rolling(win).sum().values
        f[f"subj_payers_{sfx}"] = 0.0
        f.loc[ss.index, f"subj_payers_{sfx}"] = payers
        f[f"subj_tx_{sfx}"] = 0.0
        f.loc[ss.index, f"subj_tx_{sfx}"] = cnt
    # доля разных плательщиков среди операций за 7 дней: у дропперов и подменённых QR почти все плательщики разные
    f["subj_payer_share_7d"] = (f["subj_payers_7d"] / f["subj_tx_7d"].replace(0, np.nan))
    # рост числа плательщиков: последние 24 часа против среднего дня за неделю
    f["subj_payers_spike"] = f["subj_payers_24h"] / (f["subj_payers_7d"] / 7 + 1)

    # сообщения о фроде по субъекту, поступившие строго до операции (метки приходят с задержкой)
    sj = pd.DataFrame({"tx_id": tx["tx_id"], "subj": subj})
    ev = labels.dropna(subset=["report_ts"])[["tx_id", "report_ts"]].merge(sj, on="tx_id").dropna(subset=["subj"])
    q = pd.DataFrame({"subj": s["subj"], "t": s["ts"].astype("datetime64[ns]"), "ev": 0, "row": s.index})
    e = pd.DataFrame({"subj": ev["subj"], "t": ev["report_ts"].astype("datetime64[ns]"), "ev": 1, "row": -1})
    allr = pd.concat([q, e], ignore_index=True).sort_values(["subj", "t", "ev"], kind="stable")  # при равенстве времени запрос раньше
    allr["known"] = allr.groupby("subj")["ev"].cumsum()
    qq = allr[allr["ev"] == 0]
    f["subj_known_frauds"] = 0.0
    f.loc[qq["row"].values, "subj_known_frauds"] = qq["known"].values
    f["subj_has_known_fraud"] = (f["subj_known_frauds"] > 0).astype(int)
    f["subj_known_fraud_rate_7d"] = f["subj_known_frauds"] / (f["subj_tx_7d"] + 1)

    # получатель-клиент банка: стаж на момент операции; внешний счёт
    ten = clients.set_index("client_id")["tenure_days"]
    days_from_start = (tx["ts"] - tx["ts"].min().normalize()).dt.days
    f["recipient_tenure_days"] = (tx["recipient_id"].map(ten) + days_from_start).where(tx["tx_type"] != "transfer_own")
    f["recipient_external"] = tx["recipient_id"].fillna("").str.startswith("EXT_").astype(int)


def aux_baselines(aux, tx_ref):
    """Простые правила по дополнительным журналам: проверка, что сигнал в данных есть, но не идеален.
    Считаем PR-AUC: при сильном дисбалансе ROC AUC завышает качество правила."""
    out = {}
    d = aux["disputes"].sort_values("dispute_ts").merge(tx_ref, on="tx_id", how="left")
    d["prior_disputes"] = d.groupby("client_id").cumcount()
    # ложный спор оспаривает операцию, похожую на обычное поведение клиента: своё устройство, свой город
    usual = (~d["foreign"].fillna(False)) & (~d["away"].fillna(False))
    out["disputes_false"] = round(average_precision_score(d["is_false_dispute"], d["prior_disputes"] + usual.astype(int)), 3)
    ap = aux["applications"]
    shared = sum(ap.groupby(c)["client_id"].transform("count") - 1 for c in ["phone_id", "device_id", "address_id"])
    young = ap["age_band"].isin(["18-24", "25-34"]).astype(int)
    out["applications_fraud"] = round(average_precision_score(ap["is_fraud"], shared + 0.3 * young), 3)
    e = aux["employee_actions"]
    night = e["ts"].dt.hour.isin([20, 21, 22, 23, 0, 1, 2]).astype(int)
    out["employee_actions_fraud"] = round(average_precision_score(e["is_fraud"], night + 0.5 * (e["action"] == "change_phone")), 3)
    a = aux["atm_events"]
    sus = a["event_type"].isin(["unknown_usb_device", "dispense_without_transaction", "dispenser_reconnected"]).astype(int)
    out["atm_events_attack"] = round(average_precision_score(a["is_attack"], sus + 0.3 * a["ts"].dt.hour.isin([0, 1, 2, 3, 4])), 3)
    return out


def vdr_at(score, y, amount, rate):
    k = max(1, int(len(score) * rate))
    top = np.argsort(-score)[:k]
    caught = amount[top][y[top] == 1].sum()
    total = amount[y == 1].sum()
    fp = (y[top] == 0).sum()
    tp = (y[top] == 1).sum()
    return caught / total, (fp / tp if tp else float("inf"))


def prequential(tx, X, labels, folds=4, block_days=7, delay_days=30, train_days=30, seed=1):
    """Prequential-валидация (Fraud Detection Handbook, гл. 5): несколько проверочных блоков по block_days,
    каждый следующий раньше предыдущего на block_days. Для каждого блока обучение на train_days дней,
    закончившихся за delay_days до начала блока, на метках, известных к началу блока.
    Задержка 30 дней вместо 7 из Handbook: медиана задержки сообщения о фроде в наборе 18 дней."""
    lab = tx[["tx_id"]].merge(labels[["tx_id", "report_ts", "fraud_type"]], on="tx_id", how="left")
    y_true = lab["fraud_type"].notna().astype(int).values
    t0 = tx["ts"].min().normalize()
    day = ((tx["ts"] - t0).dt.total_seconds() / 86400).values
    last_day = int(np.ceil(day.max()))
    rows, caught, total = [], {}, {}
    for k in range(folds):
        start = last_day - block_days * (k + 1)
        te = (day >= start) & (day < start + block_days)
        tr = (day >= start - delay_days - train_days) & (day < start - delay_days)
        if tr.sum() == 0 or (start - delay_days - train_days) < 0:
            break
        y_known = (lab["report_ts"].notna() & (lab["report_ts"] <= t0 + pd.Timedelta(days=start))).astype(int).values
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                               verbose=-1, random_state=seed).fit(X[tr], y_known[tr])
        p = m.predict_proba(X[te])[:, 1]
        yt = y_true[te]
        v, fpr = vdr_at(p, yt, tx.loc[te, "amount_kzt"].values, 0.005)
        rows.append({"test_days": [start + 1, start + block_days], "test_frauds": int(yt.sum()),
                     "auc_roc": roc_auc_score(yt, p), "pr_auc": average_precision_score(yt, p),
                     "vdr_at_0.5pct": v, "fp_per_fraud_at_0.5pct": fpr})
        thr = np.sort(p)[::-1][max(1, int(len(p) * 0.005)) - 1]
        ft = lab.loc[te, "fraud_type"].values
        for t in pd.unique(ft[pd.notna(ft)]):
            sel = ft == t
            caught[t] = caught.get(t, 0) + int((p[sel] >= thr).sum())
            total[t] = total.get(t, 0) + int(sel.sum())
    df = pd.DataFrame(rows)
    out = {"folds": len(rows), "block_days": block_days, "delay_days": delay_days, "train_days": train_days,
           "per_fold": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]}
    for c in ["auc_roc", "pr_auc", "vdr_at_0.5pct", "fp_per_fraud_at_0.5pct"]:
        out[f"{c}_mean"] = round(float(df[c].mean()), 4)
        out[f"{c}_std"] = round(float(df[c].std()), 4)
    out["recall_by_type_at_0.5pct_pooled"] = {t: {"recall": round(caught[t] / total[t], 3), "cases": total[t]}
                                              for t in sorted(total)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--no-network", action="store_true", help="без признаков сети получателей и мерчантов (FR-49)")
    ap.add_argument("--no-longterm", action="store_true", help="без признаков растянутых схем (лжеинвестиции)")
    ap.add_argument("--folds", type=int, default=4, help="число блоков prequential-валидации по 7 дней; 0: не считать")
    a = ap.parse_args()
    tx = pd.read_parquet(f"{a.data}/transactions.parquet")
    clients = pd.read_parquet(f"{a.data}/clients.parquet")
    labels = pd.read_parquet(f"{a.data}/labels.parquet")
    watchlist = pd.read_csv(f"{a.data}/watchlist.csv", parse_dates=["listed_ts"])
    aux = {k: pd.read_parquet(f"{a.data}/{k}.parquet") for k in
           ["sim_events", "biometric_checks", "disputes", "applications", "employee_actions", "atm_events"]}

    tx, X = features(tx, clients, watchlist, aux, None if a.no_network else labels, longterm=not a.no_longterm)
    lab = tx[["tx_id"]].merge(labels[["tx_id", "report_ts"]], on="tx_id", how="left")
    truth = lab["report_ts"].notna() | tx["tx_id"].isin(labels["tx_id"])   # полная истина для оценки
    y_true = tx["tx_id"].isin(labels["tx_id"]).astype(int).values

    t0 = tx["ts"].min().normalize()
    train_end = t0 + pd.Timedelta(days=60)
    label_cutoff = t0 + pd.Timedelta(days=60)          # что известно о фроде на дату обучения
    maturity = pd.Timedelta(days=30)                    # последние 30 дней до среза не считаем легитимными
    tr = (tx["ts"] < train_end - maturity).values
    te = (tx["ts"] >= train_end).values
    y_known = (lab["report_ts"].notna() & (lab["report_ts"] <= label_cutoff)).astype(int).values

    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                               verbose=-1, random_state=1)
    model.fit(X[tr], y_known[tr])
    p = model.predict_proba(X[te])[:, 1]
    yt = y_true[te]
    amt = tx.loc[te, "amount_kzt"].values
    res = {
        "train_rows": int(tr.sum()), "train_frauds_known": int(y_known[tr].sum()),
        "train_frauds_true": int(y_true[tr].sum()),
        "test_rows": int(te.sum()), "test_frauds": int(yt.sum()),
        "auc_roc": round(roc_auc_score(yt, p), 4),
        "pr_auc": round(average_precision_score(yt, p), 4),
    }
    for rate in [0.001, 0.005]:
        v, fpr = vdr_at(p, yt, amt, rate)
        res[f"vdr_at_{rate*100:.1f}pct_interventions"] = round(v, 4)
        res[f"false_positives_per_fraud_at_{rate*100:.1f}pct"] = round(fpr, 2)
    by = pd.DataFrame({"t": tx.loc[te].merge(labels[["tx_id", "fraud_type"]], on="tx_id", how="left")["fraud_type"].values,
                       "p": p})
    thr = np.sort(p)[::-1][max(1, int(len(p) * 0.005)) - 1]
    res["recall_by_type_at_0.5pct"] = {k: round(float((g.p >= thr).mean()), 3)
                                       for k, g in by.dropna(subset=["t"]).groupby("t")}
    imp = pd.Series(model.booster_.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    res["top_features_gain"] = {k: round(float(v), 1) for k, v in imp.head(10).items()}
    # проверка утечек: модель на одном признаке «сумма» не должна быть идеальной
    res["auc_amount_only"] = round(roc_auc_score(yt, tx.loc[te, "amount_kzt"].values), 4)
    tx_ref = pd.DataFrame({"tx_id": tx["tx_id"], "foreign": X["foreign_ip"].astype(bool) | X["foreign_merchant"].astype(bool),
                           "away": X["away_from_home"].astype(bool)})
    res["aux_baselines_pr_auc"] = aux_baselines(aux, tx_ref)
    if a.folds > 0:
        res["prequential"] = prequential(tx, X, labels, folds=a.folds)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(f"{a.data}/validation_report.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
