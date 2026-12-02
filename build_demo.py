"""
Сборка демо-интерфейса: одна HTML-страница с данными, открывается в браузере без сервера.

Что считает: обучает модель на днях 1–30, оценивает операции дней 61–90, собирает очередь аналитика
с причинами решений (SHAP), распределение скоров для настройки порогов Decision Engine,
prequential-метрики трёх наборов признаков и результаты моделей дополнительных журналов.

Запуск:  python build_demo.py --data data            # около 4 минут
Сценарии и сравнение с правилами попадают на страницу, если перед сборкой запущены scenarios.py и rules.py.
Результат: data/demo.html
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb

import validate as V
import aux_models as A
from explain_serve import NAMES, to_numeric
from link_graph import LinkIndex

TYPE_RU = {
    "fake_shop": "Фиктивный магазин", "phone_scam": "Ложный звонок", "investment_scam": "Лжеинвестиции",
    "messenger_friend": "Взлом мессенджера", "credit_fraud": "Кредитное мошенничество", "account_takeover": "Захват учётной записи",
    "sim_swap": "Перевыпуск SIM", "remote_access": "Удалённый доступ", "deepfake_biometric": "Дипфейк при биометрии",
    "card_theft": "Кража карты", "atm_skimming": "Скимминг", "cnp_ecom": "Покупка без карты",
    "dropper_cashout": "Вывод денег дроппером", "qr_substitution": "Подмена QR",
}
TX_RU = {"pos": "Оплата картой", "qr_payment": "Оплата по QR", "ecom": "Интернет-покупка", "atm_withdrawal": "Снятие в банкомате",
         "p2p_phone": "Перевод по номеру", "transfer_own": "Между своими счетами", "payment_utility": "Коммунальные платежи",
         "loan_disbursement": "Выдача займа"}
NET = ["subj_payers_24h", "subj_tx_24h", "subj_payers_7d", "subj_tx_7d", "subj_payer_share_7d", "subj_payers_spike",
       "subj_known_frauds", "subj_has_known_fraud", "subj_known_fraud_rate_7d", "recipient_tenure_days", "recipient_external"]
LONG = ["out_growth", "out_up_streak", "out_gap_days", "out_sum_14d", "inv_cnt_14d", "inv_foreign_14d"]
BIN = 0.0001        # шаг распределения скоров: 0,01% операций
TOP_SHARE = 0.075   # распределение хранится для верхних 7,5% операций (максимум MFA + ручная проверка + отказ)


def r(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--queue", type=int, default=1500, help="сколько операций с наибольшим скором показать в очереди")
    ap.add_argument("--template", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_template.html"))
    a = ap.parse_args()
    d = a.data

    tx, X, lab = __import__("explain_serve").load(d)
    labels = pd.read_parquet(f"{d}/labels.parquet")
    Xn, cats, maps = to_numeric(X)
    t0 = tx["ts"].min().normalize()
    day = (tx["ts"] - t0).dt.days.values
    tr, te = day < 30, day >= 60
    y_known = (lab["report_ts"].notna() & (lab["report_ts"] <= t0 + pd.Timedelta(days=60))).astype(int).values
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                               verbose=-1, random_state=1).fit(Xn[tr], y_known[tr], categorical_feature=cats)
    booster = model.booster_
    cols = list(Xn.columns)

    T = tx.loc[te].reset_index(drop=True)
    Xte = Xn[te].reset_index(drop=True)
    score = model.predict_proba(Xte)[:, 1]
    ft = lab.loc[te, "fraud_type"].reset_index(drop=True)
    isf = ft.notna().values
    amt = T["amount_kzt"].values
    order = np.argsort(-score)

    # распределение скоров по рангу: корзины по 0,01% операций
    n = len(score)
    step = max(1, int(round(n * BIN)))
    nb = int(np.ceil(n * TOP_SHARE / step))
    bins = []
    for b in range(nb):
        idx = order[b * step:(b + 1) * step]
        types = pd.Series(ft.values[idx]).dropna().value_counts().to_dict()
        bins.append({"n": int(len(idx)), "f": int(isf[idx].sum()), "fa": round(float(amt[idx][isf[idx]].sum())),
                     "s": r(score[idx[-1]], 5), "t": {k: int(v) for k, v in types.items()}})
    totals = {"ops": int(n), "frauds": int(isf.sum()), "fraud_amount": round(float(amt[isf].sum())),
              "days": int(len(np.unique(day[te]))), "bin_share": BIN,
              "by_type": {k: int(v) for k, v in ft.value_counts().items()}}

    # очередь аналитика: операции с наибольшим скором и причины решения
    top = order[:a.queue]
    contrib = booster.predict(Xte.iloc[top], pred_contrib=True)
    base = float(contrib[0, -1])
    show = ["amount_vs_client_mean", "n_prev_tx", "tenure_days", "new_recipient", "new_device", "device_clients_so_far",
            "away_from_home", "foreign_ip", "call_active", "screen_sharing", "remote_access_app", "sim_swap_24h",
            "min_since_loan", "subj_payers_7d", "recipient_tenure_days", "subj_known_frauds", "out_up_streak", "inv_foreign_14d"]
    def shown(col, v):
        """Значение признака для показа: категории расшифровываются из кодов."""
        if col in maps:
            if pd.isna(v):
                return None
            lab_ = str(maps[col][int(v)])
            return TX_RU.get(lab_, lab_) if col == "tx_type" else lab_
        return r(v, 3)

    queue = []
    for k, i in enumerate(top):
        c = contrib[k, :-1]
        o = np.argsort(-np.abs(c))[:6]
        row = T.iloc[i]
        queue.append({
            "id": row["tx_id"], "ts": row["ts"].strftime("%d.%m %H:%M"),
            "t": int((row["ts"] - t0).total_seconds() // 60), "type": TX_RU.get(row["tx_type"], row["tx_type"]),
            "channel": row["channel"], "amount": round(float(row["amount_kzt"])), "city": row["city"] if pd.notna(row["city"]) else "",
            "client": row["client_id"], "recipient": row["recipient_id"] if pd.notna(row["recipient_id"]) else (
                row["merchant_id"] if pd.notna(row["merchant_id"]) else ""),
            "score": r(score[i]), "rank": k,
            "truth": TYPE_RU.get(ft.iloc[i], ft.iloc[i]) if pd.notna(ft.iloc[i]) else "",
            "shap": [{"f": cols[j], "n": NAMES.get(cols[j], cols[j]), "v": shown(cols[j], Xte.iat[i, j]), "c": r(c[j], 3)} for j in o],
            "facts": {f: r(Xte.at[i, f], 3) for f in show if f in Xte.columns and pd.notna(Xte.at[i, f])},
        })

    # граф связей вокруг каждой операции очереди (только прошлое)
    truth_path = f"{d}/truth_droppers.csv"
    droppers = pd.read_csv(truth_path)["client_id"].tolist() if os.path.exists(truth_path) else []
    G = LinkIndex(tx, pd.read_parquet(f"{d}/clients.parquet"), labels, droppers)
    for q, i in zip(queue, top):
        row = T.iloc[i]
        subj = row["recipient_id"] if pd.notna(row["recipient_id"]) else (row["merchant_id"] if pd.notna(row["merchant_id"]) else None)
        if row["tx_type"] == "transfer_own":
            subj = None
        q["graph"] = G.around(row["client_id"], subj, row["device_id"] if pd.notna(row["device_id"]) else None, row["ts"])

    # качество: prequential для трёх наборов признаков на одних и тех же признаках
    full = list(X.columns)
    sets = {"base": [c for c in full if c not in NET + LONG], "net": [c for c in full if c not in LONG], "full": full}
    quality = {}
    for name, cs in sets.items():
        q = V.prequential(tx, X[cs], labels, folds=4)
        quality[name] = {"n_features": len(cs),
                         **{k: q[k] for k in q if k.endswith("_mean") or k.endswith("_std")},
                         "folds": [{"days": f["test_days"], "frauds": f["test_frauds"], "pr_auc": f["pr_auc"]} for f in q["per_fold"]],
                         "recall": {TYPE_RU.get(t, t): v for t, v in q["recall_by_type_at_0.5pct_pooled"].items()}}

    # модели дополнительных журналов
    cl = pd.read_parquet(f"{d}/clients.parquet")
    txr = pd.read_parquet(f"{d}/transactions.parquet")
    aux = {
        "Ложные споры": A.disputes_model(pd.read_parquet(f"{d}/disputes.parquet"), txr, cl),
        "Заявки дропперов": A.applications_model(pd.read_parquet(f"{d}/applications.parquet")),
        "Инсайдеры": A.employee_model(pd.read_parquet(f"{d}/employee_actions.parquet"), cl),
        "Атаки на банкоматы": A.atm_model(pd.read_parquet(f"{d}/atm_events.parquet")),
    }

    gen = {}
    if os.path.exists(f"{d}/generation_report.json"):
        g = json.load(open(f"{d}/generation_report.json", encoding="utf-8"))
        gen = {"transactions": g.get("transactions"), "clients": g.get("clients"), "fraud_transactions": g.get("fraud_transactions"),
               "period": g.get("period"), "params": {k: v for k, v in (g.get("params") or {}).items() if k != "out"}}

    # ежедневный фон: операций и мошеннических операций по дням проверочного периода
    dd = pd.DataFrame({"d": day[te], "f": isf})
    daily = dd.groupby("d").agg(ops=("f", "size"), frauds=("f", "sum")).reset_index()
    # сценарии по 17 видам и сравнение с правилами, если уже посчитаны (scenarios.py, rules.py)
    extra = {}
    for key, fn in [("scenarios", "scenarios.json"), ("rules", "rules_report.json")]:
        if os.path.exists(f"{d}/{fn}"):
            extra[key] = json.load(open(f"{d}/{fn}", encoding="utf-8"))
    if "rules" in extra:
        for mode in extra["rules"]["modes"].values():
            mode["recall_by_type"] = {TYPE_RU.get(t, t): v for t, v in mode["recall_by_type"].items()}
        extra["rules"]["cases_by_type"] = {TYPE_RU.get(t, t): v for t, v in extra["rules"]["cases_by_type"].items()}
    data = {**extra, "base_value": r(base), "daily": daily.astype(int).to_dict(orient="records"), "test_start_day": int(day[te].min()), "totals": totals, "bins": bins, "queue": queue, "quality": quality, "aux": aux,
            "generation": gen, "type_ru": TYPE_RU}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str).replace("</", "<\\/")
    with open(a.template, encoding="utf-8") as fh:
        html = fh.read().replace("/*__DATA__*/null", payload)
    with open(f"{d}/demo.html", "w", encoding="utf-8") as fh:
        fh.write(html)
    with open(f"{d}/demo_data.json", "w", encoding="utf-8") as fh:
        fh.write(payload)
    print(f"Готово: {d}/demo.html ({len(html) // 1024} КБ)")


if __name__ == "__main__":
    main()
