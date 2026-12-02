"""
Проверка выгрузки на соответствие формату входных данных (data_contract.md).
Работает и на синтетике, и на выгрузке банка: проверяет наличие таблиц и полей, типы, допустимые
значения, пропуски, уникальность ключей и согласованность таблиц между собой.

Итог по каждой проверке: OK, WARN (можно работать, но качество модели пострадает) или ERROR
(конвейер не запустится или даст неверный результат). Код выхода 1, если есть хотя бы один ERROR.

Запуск:  python check_data.py --data data
"""
import argparse
import json
import os
import sys

import pandas as pd

TX_TYPES = ["pos", "qr_payment", "ecom", "atm_withdrawal", "p2p_phone", "transfer_own", "payment_utility", "loan_disbursement"]
CHANNELS = ["pos", "atm", "mobile", "web"]

# поле: (тип, обязательное, допустимые значения или None)
# типы: str, ts (дата и время), num, bool, int01 (0 или 1)
CONTRACT = {
    "transactions": {
        "required_table": True,
        "fields": {
            "tx_id": ("str", True, None), "ts": ("ts", True, None), "client_id": ("str", True, None),
            "tx_type": ("str", True, TX_TYPES), "channel": ("str", True, CHANNELS), "amount_kzt": ("num", True, None),
            "mcc_group": ("str", False, None), "merchant_id": ("str", False, None), "merchant_country": ("str", False, None),
            "city": ("str", False, None), "terminal_id": ("str", False, None), "device_id": ("str", False, None),
            "ip_country": ("str", False, None), "call_active": ("bool", False, None), "screen_sharing": ("bool", False, None),
            "remote_access_app": ("bool", False, None), "recipient_id": ("str", False, None),
        },
    },
    "clients": {
        "required_table": True,
        "fields": {
            "client_id": ("str", True, None), "tenure_days": ("num", True, None), "home_city": ("str", False, None),
            "segment": ("str", False, None), "age_band": ("str", False, None), "phone_id": ("str", False, None),
        },
    },
    "labels": {
        "required_table": True,
        "fields": {
            "tx_id": ("str", True, None), "report_ts": ("ts", True, None), "fraud_type": ("str", False, None),
        },
    },
    "watchlist": {"required_table": False, "file": "watchlist.csv",
                  "fields": {"subject_id": ("str", True, None), "listed_ts": ("ts", True, None)}},
    "sim_events": {"required_table": False,
                   "fields": {"client_id": ("str", True, None), "ts": ("ts", True, None), "phone_id": ("str", False, None)}},
    "biometric_checks": {"required_table": False,
                         "fields": {"client_id": ("str", True, None), "ts": ("ts", True, None),
                                    "liveness_score": ("num", True, None), "face_match_score": ("num", False, None)}},
    "disputes": {"required_table": False,
                 "fields": {"tx_id": ("str", True, None), "client_id": ("str", True, None), "dispute_ts": ("ts", True, None),
                            "reason": ("str", False, None), "is_false_dispute": ("int01", False, None)}},
    "applications": {"required_table": False,
                     "fields": {"client_id": ("str", True, None), "ts": ("ts", True, None), "phone_id": ("str", True, None),
                                "device_id": ("str", False, None), "address_id": ("str", False, None),
                                "channel": ("str", False, None), "age_band": ("str", False, None), "is_fraud": ("int01", False, None)}},
    "employee_actions": {"required_table": False,
                         "fields": {"ts": ("ts", True, None), "employee_id": ("str", True, None), "action": ("str", True, None),
                                    "client_id": ("str", True, None), "branch_city": ("str", False, None),
                                    "is_fraud": ("int01", False, None)}},
    "atm_events": {"required_table": False,
                   "fields": {"ts": ("ts", True, None), "terminal_id": ("str", True, None), "event_type": ("str", True, None),
                              "is_attack": ("int01", False, None)}},
}

# доля пропусков в желательном поле, выше которой выдаётся WARN
NULL_WARN = {"device_id": 0.9, "recipient_id": 0.95, "merchant_id": 0.95, "city": 0.5, "terminal_id": 0.98}


class Report:
    def __init__(self):
        self.items = []

    def add(self, level, table, check, detail=""):
        self.items.append({"level": level, "table": table, "check": check, "detail": detail})

    def counts(self):
        return {lv: sum(i["level"] == lv for i in self.items) for lv in ["OK", "WARN", "ERROR"]}


def load(data, name, spec):
    fn = spec.get("file", f"{name}.parquet")
    path = os.path.join(data, fn)
    if not os.path.exists(path):
        alt = os.path.join(data, f"{name}.csv")
        if os.path.exists(alt):
            path = alt
        else:
            return None
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)


def check_type(s, kind):
    """Доля значений, не приводимых к нужному типу (без учёта пропусков)."""
    v = s.dropna()
    if v.empty:
        return 0.0
    if kind == "ts":
        bad = pd.to_datetime(v, errors="coerce").isna()
    elif kind == "num":
        bad = pd.to_numeric(v, errors="coerce").isna()
    elif kind == "bool":
        bad = ~v.isin([True, False, 0, 1, "true", "false", "True", "False", "0", "1"])
    elif kind == "int01":
        bad = ~pd.to_numeric(v, errors="coerce").isin([0, 1])
    else:
        bad = pd.Series(False, index=v.index)
    return float(bad.mean())


def check_table(rep, name, df, spec):
    rep.add("OK", name, "таблица загружена", f"{len(df):,} строк".replace(",", " "))
    for col, (kind, req, allowed) in spec["fields"].items():
        if col not in df.columns:
            rep.add("ERROR" if req else "WARN", name, f"нет поля {col}",
                    "обязательное поле" if req else "желательное поле: часть признаков не будет посчитана")
            continue
        s = df[col]
        bad = check_type(s, kind)
        if bad > 0:
            rep.add("ERROR", name, f"тип поля {col}", f"{bad:.1%} значений не приводятся к типу {kind}")
        nulls = float(s.isna().mean())
        if req and nulls > 0:
            if col == "report_ts":   # в синтетике метки без даты сообщения: случаи, о которых не сообщили (полная истина)
                rep.add("WARN", name, f"пропуски в {col}", f"{nulls:.1%} меток без даты сообщения; в синтетике это "
                        "несообщённые случаи, в выгрузке банка дата сообщения обязательна")
            else:
                rep.add("ERROR", name, f"пропуски в {col}", f"{nulls:.1%} пропусков в обязательном поле")
        elif not req and nulls > NULL_WARN.get(col, 0.99):
            rep.add("WARN", name, f"пропуски в {col}", f"{nulls:.1%} пропусков")
        if allowed is not None:
            unknown = sorted(set(s.dropna().unique()) - set(allowed))
            if unknown:
                rep.add("ERROR", name, f"значения {col}", f"неизвестные значения {unknown[:10]}; нужен справочник соответствия")
    extra = sorted(set(df.columns) - set(spec["fields"]))
    if extra:
        rep.add("OK", name, "дополнительные поля", f"не используются: {extra[:10]}")


def cross_checks(rep, t):
    tx, cl, lb = t.get("transactions"), t.get("clients"), t.get("labels")
    if tx is not None and "tx_id" in tx:
        dup = int(tx["tx_id"].duplicated().sum())
        rep.add("ERROR" if dup else "OK", "transactions", "уникальность tx_id", f"{dup} повторов")
    if tx is not None and "amount_kzt" in tx:
        nonpos = int((pd.to_numeric(tx["amount_kzt"], errors="coerce") <= 0).sum())
        rep.add("WARN" if nonpos else "OK", "transactions", "суммы больше нуля", f"{nonpos} операций с суммой не больше нуля")
    if tx is not None and "ts" in tx:
        ts = pd.to_datetime(tx["ts"], errors="coerce")
        days = int(-(-(ts.max() - ts.min()).total_seconds() // 86400)) if ts.notna().any() else 0
        level = "ERROR" if days < 90 else ("WARN" if days < 180 else "OK")
        rep.add(level, "transactions", "глубина истории", f"{days} дней; нужно не меньше 90, желательно 180–365")
    if tx is not None and cl is not None and "client_id" in tx and "client_id" in cl:
        miss = float((~tx["client_id"].isin(cl["client_id"])).mean())
        rep.add("ERROR" if miss > 0.01 else ("WARN" if miss > 0 else "OK"), "clients", "клиенты операций есть в clients",
                f"{miss:.2%} операций с неизвестным клиентом")
    if tx is not None and lb is not None and "tx_id" in lb:
        miss = int((~lb["tx_id"].isin(tx["tx_id"])).sum())
        rep.add("ERROR" if miss else "OK", "labels", "метки ссылаются на операции", f"{miss} меток без операции")
        share = len(lb) / max(1, len(tx))
        rep.add("WARN" if share < 1e-5 else "OK", "labels", "доля меток", f"{share:.4%} операций размечены как фрод")
        if "report_ts" in lb:
            m = lb.merge(tx[["tx_id", "ts"]], on="tx_id", how="inner")
            early = int((pd.to_datetime(m["report_ts"], errors="coerce") < pd.to_datetime(m["ts"], errors="coerce")).sum())
            rep.add("ERROR" if early else "OK", "labels", "сообщение не раньше операции",
                    f"{early} меток с датой сообщения раньше операции: вероятна ошибка выгрузки или часовых поясов")
    if tx is not None and "channel" in tx and "device_id" in tx:
        remote = tx["channel"].isin(["mobile", "web"])
        if remote.any():
            nulls = float(tx.loc[remote, "device_id"].isna().mean())
            rep.add("WARN" if nulls > 0.2 else "OK", "transactions", "устройство в ДБО",
                    f"{nulls:.1%} операций мобильного и интернет-банкинга без device_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    rep, tables = Report(), {}
    for name, spec in CONTRACT.items():
        df = load(a.data, name, spec)
        if df is None:
            rep.add("ERROR" if spec["required_table"] else "WARN", name, "нет таблицы",
                    "обязательная таблица" if spec["required_table"] else "необязательная: связанные признаки не будут посчитаны")
            continue
        tables[name] = df
        check_table(rep, name, df, spec)
    cross_checks(rep, tables)
    for i in rep.items:
        if i["level"] != "OK":
            print(f"[{i['level']}] {i['table']}: {i['check']}. {i['detail']}")
    c = rep.counts()
    print(f"Итого: OK {c['OK']}, WARN {c['WARN']}, ERROR {c['ERROR']}")
    with open(os.path.join(a.data, "check_report.json"), "w", encoding="utf-8") as fh:
        json.dump({"counts": c, "items": rep.items}, fh, ensure_ascii=False, indent=2)
    sys.exit(1 if c["ERROR"] else 0)


if __name__ == "__main__":
    main()
