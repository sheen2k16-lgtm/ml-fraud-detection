"""
Decision Engine: перевод скора модели в решения Approve / MFA / Manual Review / Decline.

Пороги задаются долей трафика, а не значением скора: доля операций на ручную проверку
определяется числом аналитиков, доля MFA определяется допустимым неудобством для клиентов.
Пороги подбираются на калибровочном периоде (дни 31–60) и применяются к проверочному (дни 61–90),
чтобы не подгонять их под проверку.

Правило поверх модели: получатель или мерчант в списке подозреваемых (аналог Антифрод-центра)
отправляется на ручную проверку, если модель не дала Decline. Это упрощение: по постановлению
НБ РК № 54 совпадение с базой о событиях означает отказ, с базой о попытках приостановление;
в синтетике эти базы не различаются.

Запуск:  python decision_engine.py --data data
         python decision_engine.py --data data --decline-rate 0.0005 --review-rate 0.003 --mfa-rate 0.01
"""
import argparse
import json

import numpy as np
import pandas as pd
import lightgbm as lgb

import validate as V

DECISIONS = ["Decline", "Manual Review", "MFA", "Approve"]


def train_and_score(data):
    tx = pd.read_parquet(f"{data}/transactions.parquet")
    clients = pd.read_parquet(f"{data}/clients.parquet")
    labels = pd.read_parquet(f"{data}/labels.parquet")
    watchlist = pd.read_csv(f"{data}/watchlist.csv", parse_dates=["listed_ts"])
    aux = {k: pd.read_parquet(f"{data}/{k}.parquet") for k in
           ["sim_events", "biometric_checks", "disputes", "applications", "employee_actions", "atm_events"]}
    tx, X = V.features(tx, clients, watchlist, aux, labels)
    lab = tx[["tx_id"]].merge(labels[["tx_id", "report_ts", "fraud_type"]], on="tx_id", how="left")
    t0 = tx["ts"].min().normalize()
    day = (tx["ts"] - t0).dt.days.values
    tr = day < 30
    y_known = (lab["report_ts"].notna() & (lab["report_ts"] <= t0 + pd.Timedelta(days=60))).astype(int).values
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                               verbose=-1, random_state=1)
    model.fit(X[tr], y_known[tr])
    out = pd.DataFrame({"tx_id": tx["tx_id"], "day": day, "amount": tx["amount_kzt"],
                        "score": model.predict_proba(X)[:, 1], "listed": X["recipient_listed"].values,
                        "fraud_type": lab["fraud_type"].values})
    out["is_fraud"] = out["fraud_type"].notna().astype(int)
    return out


def thresholds(scores, decline_rate, review_rate, mfa_rate):
    """Пороги скора по долям трафика: верхние decline_rate операций, затем review_rate, затем mfa_rate."""
    q = np.quantile(scores, [1 - decline_rate, 1 - decline_rate - review_rate, 1 - decline_rate - review_rate - mfa_rate])
    return {"Decline": float(q[0]), "Manual Review": float(q[1]), "MFA": float(q[2])}


def decide(df, thr):
    d = np.full(len(df), "Approve", dtype=object)
    d[df["score"] >= thr["MFA"]] = "MFA"
    d[df["score"] >= thr["Manual Review"]] = "Manual Review"
    d[(df["listed"] == 1) & (df["score"] < thr["Decline"])] = "Manual Review"
    d[df["score"] >= thr["Decline"]] = "Decline"
    return d


def report(df, days):
    rows = []
    total_fraud_amt = df.loc[df["is_fraud"] == 1, "amount"].sum()
    for dec in DECISIONS:
        g = df[df["decision"] == dec]
        fr = g["is_fraud"] == 1
        rows.append({
            "decision": dec,
            "operations": int(len(g)),
            "per_day": round(len(g) / days, 1),
            "share_pct": round(100 * len(g) / len(df), 3),
            "frauds": int(fr.sum()),
            "precision_pct": round(100 * fr.mean(), 1) if len(g) else None,
            "fraud_amount_share_pct": round(100 * g.loc[fr, "amount"].sum() / total_fraud_amt, 1),
            "legit_operations": int((~fr).sum()),
        })
    by_type = pd.crosstab(df.loc[df["is_fraud"] == 1, "fraud_type"], df.loc[df["is_fraud"] == 1, "decision"]) \
        .reindex(columns=DECISIONS, fill_value=0)
    return rows, by_type


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--decline-rate", type=float, default=0.0005, help="доля операций с автоматическим отказом")
    ap.add_argument("--review-rate", type=float, default=0.003, help="доля операций на ручную проверку")
    ap.add_argument("--mfa-rate", type=float, default=0.01, help="доля операций с дополнительной аутентификацией")
    a = ap.parse_args()

    df = train_and_score(a.data)
    cal = df[(df["day"] >= 30) & (df["day"] < 60)]
    test = df[df["day"] >= 60].copy()
    thr = thresholds(cal["score"].values, a.decline_rate, a.review_rate, a.mfa_rate)
    test["decision"] = decide(test, thr)
    days = test["day"].nunique()
    rows, by_type = report(test, days)

    caught = test[test["decision"].isin(["Decline", "Manual Review"])]
    res = {
        "policy": {"decline_rate": a.decline_rate, "review_rate": a.review_rate, "mfa_rate": a.mfa_rate},
        "thresholds_from_calibration_days_31_60": {k: round(v, 5) for k, v in thr.items()},
        "test_days": int(days), "test_operations": int(len(test)), "test_frauds": int(test["is_fraud"].sum()),
        "decisions": rows,
        "stopped_or_reviewed_fraud_amount_pct": round(100 * caught.loc[caught["is_fraud"] == 1, "amount"].sum()
                                                       / test.loc[test["is_fraud"] == 1, "amount"].sum(), 1),
        "frauds_by_type_and_decision": by_type.to_dict(orient="index"),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(f"{a.data}/decision_report.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
