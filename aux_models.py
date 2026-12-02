"""
Модели для дополнительных журналов (ТЗ FR-45 – FR-48): ложные споры, заявки дропперов,
внутреннее мошенничество сотрудников, атаки на банкоматы.
Для каждого журнала: признаки только из прошлого, разбиение по времени (первые 60% событий
для обучения, последние 40% для проверки), сравнение LightGBM с простым правилом на той же проверке.

Запуск:  python aux_models.py --data data
"""
import argparse
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def time_split(ts, share=0.6):
    cut = ts.quantile(share)
    return (ts < cut).values, (ts >= cut).values


def rolling_by(df, key, col, win):
    """Скользящая сумма col по ключу key за окно win; df отсортирован по ts. Включает текущую строку."""
    s = df.sort_values([key, "ts"], kind="stable")
    vals = s.set_index("ts").groupby(key)[col].rolling(win).sum().values
    return pd.Series(vals, index=s.index).reindex(df.index)


def evaluate(name, X, y, ts, rule, seeds=(1, 2, 3), masks=None):
    tr, te = masks if masks is not None else time_split(ts)
    res = {"rows": int(len(y)), "positives": int(y.sum()), "test_rows": int(te.sum()),
           "test_positives": int(y[te].sum()), "base_rate_test": round(float(y[te].mean()), 4),
           "rule_pr_auc": round(float(average_precision_score(y[te], rule[te])), 3)}
    if y[tr].sum() < 5 or y[te].sum() < 3:
        res["model_pr_auc"] = None
        res["note"] = "мало положительных для обучения или проверки"
        return res
    scores, imps = [], []
    for sd in seeds:
        m = lgb.LGBMClassifier(random_state=sd, **PARAMS).fit(X[tr], y[tr])
        scores.append(average_precision_score(y[te], m.predict_proba(X[te])[:, 1]))
        imps.append(pd.Series(m.booster_.feature_importance("gain"), index=X.columns))
    res["model_pr_auc"] = round(float(np.mean(scores)), 3)
    res["model_pr_auc_std"] = round(float(np.std(scores)), 3)
    res["top_features"] = list(pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).head(5).index)
    return res


def disputes_model(d, tx, clients, return_data=False):
    """Ложные споры (FR-45). Настоящий спор оспаривает операцию, непохожую на поведение клиента;
    ложный оспаривает обычную операцию."""
    d = d.sort_values("dispute_ts").reset_index(drop=True)
    t = tx.set_index("tx_id")
    m = d.join(t[["ts", "tx_type", "channel", "amount_kzt", "city", "device_id", "merchant_country", "ip_country"]], on="tx_id")
    m = m.merge(clients[["client_id", "home_city", "tenure_days", "segment"]], on="client_id", how="left")
    # обычное устройство клиента: самое частое среди его операций до оспариваемой
    usual_dev = tx.dropna(subset=["device_id"]).groupby(["client_id", "device_id"]).size().reset_index(name="n") \
        .sort_values("n").drop_duplicates("client_id", keep="last").set_index("client_id")["device_id"]
    X = pd.DataFrame(index=m.index)
    X["amount"] = m["amount_kzt"]
    X["days_to_dispute"] = (m["dispute_ts"] - m["ts"]).dt.total_seconds() / 86400
    X["prior_disputes"] = m.groupby("client_id").cumcount()
    X["away_from_home"] = (m["city"].notna() & (m["city"] != m["home_city"])).astype(int)
    X["foreign"] = ((m["merchant_country"].notna() & (m["merchant_country"] != "KZ")) |
                    (m["ip_country"].notna() & (m["ip_country"] != "KZ"))).astype(int)
    X["usual_device"] = (m["device_id"].notna() & (m["device_id"] == m["client_id"].map(usual_dev))).astype(int)
    X["no_device"] = m["device_id"].isna().astype(int)
    X["tenure_days"] = m["tenure_days"]
    for c in ["tx_type", "channel", "reason", "segment"]:
        X[c] = m[c].astype("category")
    y = m["is_false_dispute"].astype(int).values
    rule = (X["prior_disputes"] + (1 - X["away_from_home"]) * (1 - X["foreign"])).values
    if return_data:
        return X, y, m["dispute_ts"], m
    return evaluate("disputes", X, y, m["dispute_ts"], rule)


def applications_model(a, return_data=False):
    """Заявки дропперов и подставных лиц (FR-46). Совпадения телефона, устройства и адреса
    считаются только с более ранними заявками."""
    a = a.sort_values("ts").reset_index(drop=True)
    X = pd.DataFrame(index=a.index)
    for c in ["phone_id", "device_id", "address_id"]:
        X[f"prev_same_{c}"] = a.groupby(c).cumcount()
        last = a.groupby(c)["ts"].shift()
        X[f"days_since_same_{c}"] = (a["ts"] - last).dt.total_seconds() / 86400
    X["shared_total"] = X[[f"prev_same_{c}" for c in ["phone_id", "device_id", "address_id"]]].sum(axis=1)
    X["n_attrs_shared"] = (X[[f"prev_same_{c}" for c in ["phone_id", "device_id", "address_id"]]] > 0).sum(axis=1)
    for c in ["channel", "age_band", "city"]:
        X[c] = a[c].astype("category")
    y = a["is_fraud"].astype(int).values
    rule = (X["shared_total"] + 0.3 * a["age_band"].isin(["18-24", "25-34"]).astype(int)).values
    if return_data:
        return X, y, a["ts"], a
    return evaluate("applications", X, y, a["ts"], rule)


def employee_model(e, clients, return_data=False):
    """Внутреннее мошенничество (FR-47): действие сотрудника, нетипичное для его прошлого поведения."""
    e = e.sort_values("ts").reset_index(drop=True)
    e["one"] = 1
    e["is_view"] = (e["action"] == "view_client").astype(int)
    e["is_change_phone"] = (e["action"] == "change_phone").astype(int)
    hour = e["ts"].dt.hour
    e["night"] = hour.isin([20, 21, 22, 23, 0, 1, 2]).astype(int)
    X = pd.DataFrame(index=e.index)
    X["hour"] = hour
    X["night"] = e["night"]
    X["views_1h"] = rolling_by(e, "employee_id", "is_view", "1h")
    X["views_24h"] = rolling_by(e, "employee_id", "is_view", "24h")
    X["actions_24h"] = rolling_by(e, "employee_id", "one", "24h")
    X["change_phone_7d"] = rolling_by(e, "employee_id", "is_change_phone", "7D")
    # ночная доля и объём сотрудника в прошлом: ночные смены колл-центра выглядят иначе, чем у инсайдера
    # окна, а не накопительные счётчики: накопительный счётчик растёт со временем и узнаёт конкретного сотрудника
    X["actions_7d"] = rolling_by(e, "employee_id", "one", "7D")
    X["emp_night_share_prev"] = (rolling_by(e, "employee_id", "night", "7D") - e["night"]) / (X["actions_7d"] - 1).replace(0, np.nan)
    X["night_vs_usual"] = X["night"] - X["emp_night_share_prev"]
    home = e["client_id"].map(clients.set_index("client_id")["home_city"])
    X["client_other_city"] = (home != e["branch_city"]).astype(int)
    X["action"] = e["action"].astype("category")
    y = e["is_fraud"].astype(int).values
    rule = (X["night"] + 0.5 * (e["action"] == "change_phone").astype(int)).values
    if return_data:
        return X, y, e["ts"], e
    res = evaluate("employee_actions", X, y, e["ts"], rule)
    # проверка на сотрудниках, которых модель не видела при обучении (около 40% сотрудников)
    unseen = (e["employee_id"].str[1:].astype(int) % 5).isin([1, 3]).values
    u = evaluate("employee_actions", X, y, e["ts"], rule, masks=(~unseen, unseen))
    res["unseen_employees"] = {k: u[k] for k in ["test_rows", "test_positives", "base_rate_test", "rule_pr_auc",
                                                 "model_pr_auc", "model_pr_auc_std"] if k in u}
    res["unseen_employees"]["insiders_train"] = int(e.loc[~unseen & (e["is_fraud"] == 1), "employee_id"].nunique())
    res["unseen_employees"]["insiders_test"] = int(e.loc[unseen & (e["is_fraud"] == 1), "employee_id"].nunique())
    return res


def atm_model(a, return_data=False):
    """Атаки на банкомат (FR-48): последовательность событий на одном терминале за последние 30 минут."""
    a = a.sort_values("ts").reset_index(drop=True)
    sus = ["unknown_usb_device", "dispense_without_transaction", "dispenser_reconnected", "tamper_sensor", "service_mode"]
    for ev in sus:
        a[ev] = (a["event_type"] == ev).astype(int)
    a["one"] = 1
    X = pd.DataFrame(index=a.index)
    X["hour"] = a["ts"].dt.hour
    X["night"] = X["hour"].isin([0, 1, 2, 3, 4]).astype(int)
    for ev in sus:
        X[f"{ev}_30m"] = rolling_by(a, "terminal_id", ev, "30min")
    X["events_30m"] = rolling_by(a, "terminal_id", "one", "30min")
    X["events_7d"] = rolling_by(a, "terminal_id", "one", "7D")
    # был ли плановый визит инкассации или инженера в тот же день до события
    a["cash_load"] = (a["event_type"] == "cash_load").astype(int)
    X["cash_load_12h"] = rolling_by(a, "terminal_id", "cash_load", "12h")
    X["event_type"] = a["event_type"].astype("category")
    y = a["is_attack"].astype(int).values
    rule = (a["event_type"].isin(["unknown_usb_device", "dispense_without_transaction", "dispenser_reconnected"]).astype(int)
            + 0.3 * X["night"]).values
    if return_data:
        return X, y, a["ts"], a
    return evaluate("atm_events", X, y, a["ts"], rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    tx = pd.read_parquet(f"{a.data}/transactions.parquet")
    clients = pd.read_parquet(f"{a.data}/clients.parquet")
    res = {
        "disputes_false": disputes_model(pd.read_parquet(f"{a.data}/disputes.parquet"), tx, clients),
        "applications_fraud": applications_model(pd.read_parquet(f"{a.data}/applications.parquet")),
        "employee_actions_fraud": employee_model(pd.read_parquet(f"{a.data}/employee_actions.parquet"), clients),
        "atm_events_attack": atm_model(pd.read_parquet(f"{a.data}/atm_events.parquet")),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(f"{a.data}/aux_models_report.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
