"""
Набор экспертных правил и сравнение «только правила» против «правила + ML» (ТЗ, критерий MVP-04).

Правила написаны по описанию схем мошенничества, без подбора порогов по меткам: так работает
типичный набор правил банка до ML. Сравнение по той же prequential-схеме, что в validate.py
(4 недели, обучение на 30 днях с задержкой 30 дней):
  только правила          операции, на которых сработало хотя бы одно правило;
  только ML               столько же операций с наибольшим скором модели (та же нагрузка);
  правила + ML            правила плюс 0,5% операций с наибольшим скором модели.

Запуск:  python rules.py --data data
"""
import argparse
import json

import numpy as np
import pandas as pd
import lightgbm as lgb

import validate as V

LOG2, LOG3 = np.log(2), np.log(3)


def merchant_age_days(t):
    """Сколько дней назад мерчант впервые встретился в потоке (только прошлое)."""
    first = t.groupby("merchant_id")["ts"].transform("min")
    return ((t["ts"] - first).dt.total_seconds() / 86400).where(t["merchant_id"].notna())

# правило: (описание, целевые виды, функция X, tx -> bool)
RULES = {
    "R01": ("Получатель или мерчант в списке подозреваемых", "все виды, FR-28",
            lambda X, t: X["recipient_listed"] == 1),
    "R02": ("Перевод новому получателю во время звонка, сумма в 2 раза больше обычной", "ложные звонки",
            lambda X, t: (X["call_active"] == 1) & (X["new_recipient"] == 1) & (X["amount_vs_client_mean"] > LOG2)),
    "R03": ("Демонстрация экрана или приложение удалённого доступа во время операции", "удалённый доступ",
            lambda X, t: (X["screen_sharing"] == 1) | (X["remote_access_app"] == 1)),
    "R04": ("Операция в ДБО в течение суток после замены SIM-карты", "перевыпуск SIM",
            lambda X, t: (X["sim_swap_24h"] == 1) & t["channel"].isin(["mobile", "web"])),
    "R05": ("Новое устройство и сумма в 3 раза больше обычной", "захват учётной записи",
            lambda X, t: (X["new_device"] == 1) & (X["amount_vs_client_mean"] > LOG3)),
    "R06": ("Перевод новому получателю в течение часа после выдачи займа", "кредитное мошенничество",
            lambda X, t: (X["min_since_loan"] < 60) & (X["new_recipient"] == 1)),
    "R07": ("Займ после биометрии с низкой живостью лица (меньше 0,7)", "дипфейк",
            lambda X, t: (t["tx_type"] == "loan_disbursement") & (X["liveness_last_1h"] < 0.7)),
    "R08": ("Второе за час снятие в банкомате на новом терминале не в домашнем городе", "кража карты, скимминг",
            lambda X, t: (t["channel"] == "atm") & (X["away_from_home"] == 1) & (X["new_terminal"] == 1) & (X["cnt_1h"] >= 2)),
    "R09": ("Покупка у зарубежного мерчанта с зарубежного IP на новом устройстве", "покупки без карты",
            lambda X, t: (t["tx_type"] == "ecom") & (X["foreign_merchant"] == 1) & (X["foreign_ip"] == 1) & (X["new_device"] == 1)),
    "R10": ("Устройство используют три клиента и больше", "дропперы, захват",
            lambda X, t: X["device_clients_so_far"] >= 3),
    "R11": ("Получатель принял переводы от пяти и больше отправителей за сутки", "дропперы",
            lambda X, t: X["recipient_in_24h"] >= 5),
    "R12": ("Оплата по QR мерчанту, появившемуся меньше 7 дней назад, с пятью и больше оплатами за сутки", "подмена QR",
            lambda X, t: (t["tx_type"] == "qr_payment") & (merchant_age_days(t) < 7) & (X["merchant_in_24h"] >= 5)),
    "R13": ("Платёж на зарубежную инвестплатформу", "лжеинвестиции",
            lambda X, t: (t["mcc_group"] == "investment") & (X["foreign_merchant"] == 1)),
    "R14": ("Ночной перевод новому получателю в 3 раза больше обычного", "ложные звонки, мессенджеры",
            lambda X, t: (X["night"] == 1) & (X["new_recipient"] == 1) & (X["amount_vs_client_mean"] > LOG3)),
}


def apply_rules(tx, X):
    hits = pd.DataFrame({k: f(X, tx).fillna(False).astype(bool).values for k, (_, _, f) in RULES.items()}, index=X.index)
    return hits


def compare(tx, X, labels, folds=4, block_days=7, delay_days=30, train_days=30, ml_share=0.005, seed=1):
    lab = tx[["tx_id"]].merge(labels[["tx_id", "report_ts", "fraud_type"]], on="tx_id", how="left")
    ft = lab["fraud_type"].values
    y = pd.notna(ft).astype(int)
    amt = tx["amount_kzt"].values
    t0 = tx["ts"].min().normalize()
    day = ((tx["ts"] - t0).dt.total_seconds() / 86400).values
    last = int(np.ceil(day.max()))
    hits = apply_rules(tx, X)
    any_rule = hits.any(axis=1).values
    modes = ["rules", "ml_same_load", "rules_plus_ml"]
    agg = {m: {"flagged": 0, "tp": 0, "caught_amt": 0.0, "by_type": {}} for m in modes}
    tot = {"ops": 0, "frauds": 0, "amt": 0.0, "by_type": {}}
    per_rule = {k: {"hits": 0, "frauds": 0} for k in RULES}
    for k in range(folds):
        start = last - block_days * (k + 1)
        te = (day >= start) & (day < start + block_days)
        tr = (day >= start - delay_days - train_days) & (day < start - delay_days)
        yk = (lab["report_ts"].notna() & (lab["report_ts"] <= t0 + pd.Timedelta(days=start))).astype(int).values
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                               verbose=-1, random_state=seed).fit(X[tr], yk[tr])
        p = m.predict_proba(X[te])[:, 1]
        r = any_rule[te]
        n = te.sum()
        order = np.argsort(-p)
        ml_same = np.zeros(n, bool); ml_same[order[:max(1, int(r.sum()))]] = True
        ml_top = np.zeros(n, bool); ml_top[order[:max(1, int(n * ml_share))]] = True
        flags = {"rules": r, "ml_same_load": ml_same, "rules_plus_ml": r | ml_top}
        yt, at, ftt = y[te], amt[te], ft[te]
        tot["ops"] += int(n); tot["frauds"] += int(yt.sum()); tot["amt"] += float(at[yt == 1].sum())
        for t in pd.unique(ftt[pd.notna(ftt)]):
            tot["by_type"][t] = tot["by_type"].get(t, 0) + int((ftt == t).sum())
        for mname, f in flags.items():
            a = agg[mname]
            a["flagged"] += int(f.sum()); a["tp"] += int((f & (yt == 1)).sum())
            a["caught_amt"] += float(at[f & (yt == 1)].sum())
            for t in pd.unique(ftt[pd.notna(ftt)]):
                a["by_type"][t] = a["by_type"].get(t, 0) + int((f & (ftt == t)).sum())
        hk = hits[te]
        for rk in RULES:
            per_rule[rk]["hits"] += int(hk[rk].sum())
            per_rule[rk]["frauds"] += int((hk[rk].values & (yt == 1)).sum())
    out = {"folds": folds, "test_operations": tot["ops"], "test_frauds": tot["frauds"], "ml_share": ml_share, "modes": {}}
    for mname, a in agg.items():
        out["modes"][mname] = {
            "flagged_share_pct": round(100 * a["flagged"] / tot["ops"], 3),
            "flagged_per_day": round(a["flagged"] / (folds * block_days), 1),
            "precision_pct": round(100 * a["tp"] / max(1, a["flagged"]), 1),
            "frauds_caught_pct": round(100 * a["tp"] / tot["frauds"], 1),
            "fraud_amount_caught_pct": round(100 * a["caught_amt"] / tot["amt"], 1),
            "recall_by_type": {t: round(a["by_type"].get(t, 0) / c, 3) for t, c in sorted(tot["by_type"].items())},
        }
    out["cases_by_type"] = tot["by_type"]
    out["rules"] = {k: {"description": RULES[k][0], "target": RULES[k][1], "hits": v["hits"], "frauds": v["frauds"],
                        "precision_pct": round(100 * v["frauds"] / max(1, v["hits"]), 1)} for k, v in per_rule.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    tx = pd.read_parquet(f"{a.data}/transactions.parquet")
    clients = pd.read_parquet(f"{a.data}/clients.parquet")
    labels = pd.read_parquet(f"{a.data}/labels.parquet")
    watchlist = pd.read_csv(f"{a.data}/watchlist.csv", parse_dates=["listed_ts"])
    aux = {k: pd.read_parquet(f"{a.data}/{k}.parquet") for k in
           ["sim_events", "biometric_checks", "disputes", "applications", "employee_actions", "atm_events"]}
    tx, X = V.features(tx, clients, watchlist, aux, labels)
    res = compare(tx, X, labels)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(f"{a.data}/rules_report.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
