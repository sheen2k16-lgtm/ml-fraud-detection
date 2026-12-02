"""
Объяснимость и подготовка к промышленному инференсу (КП, разделы 4.3, 7.1, 9 п. 7).

1. SHAP-значения (TreeSHAP, встроен в LightGBM: pred_contrib=True): глобальная важность признаков
   и причины решения для каждой операции, отправленной на отказ или ручную проверку.
2. Перевод модели в ONNX и сверка прогнозов с исходной моделью.
3. Замер задержки инференса одной операции: LightGBM и ONNX Runtime.

Замеряется только сама модель. Расчёт признаков в validate.py пакетный; в эксплуатации признаки
берутся из онлайн-хранилища (в КП: Redis), его задержка сюда не входит.

Запуск:  python explain_serve.py --data data
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

import validate as V

# понятные названия признаков для причин решения
NAMES = {
    "amount": "сумма", "log_amount": "сумма", "amount_vs_client_mean": "сумма выше обычной для клиента",
    "n_prev_tx": "число операций в истории клиента", "hour": "время суток", "night": "ночь",
    "tenure_days": "стаж клиента", "call_active": "звонок во время операции", "foreign_ip": "зарубежный IP",
    "foreign_merchant": "зарубежный мерчант", "away_from_home": "операция не в домашнем городе",
    "new_recipient": "новый получатель", "new_device": "новое устройство",
    "device_clients_so_far": "устройство используют несколько клиентов", "cnt_1h": "много операций за час",
    "sum_1h": "большая сумма за час", "recipient_in_24h": "много входящих у получателя за сутки",
    "recipient_listed": "получатель в списке подозреваемых", "screen_sharing": "демонстрация экрана",
    "remote_access_app": "приложение удалённого доступа", "sim_swap_24h": "замена SIM за сутки",
    "min_since_loan": "вскоре после выдачи займа", "liveness_last_1h": "низкая живость лица при биометрии",
    "new_terminal": "новый банкомат", "merchant_in_24h": "всплеск плательщиков у мерчанта",
    "merchant_first_seen": "новый мерчант", "new_recipients_30d": "много новых получателей за 30 дней",
    "subj_payers_24h": "много разных плательщиков у получателя за сутки",
    "subj_payers_7d": "много разных плательщиков у получателя за неделю",
    "subj_tx_24h": "много операций у получателя за сутки", "subj_tx_7d": "много операций у получателя за неделю",
    "subj_payer_share_7d": "почти все плательщики получателя разные",
    "subj_payers_spike": "всплеск плательщиков у получателя", "subj_known_frauds": "по получателю были сообщения о фроде",
    "subj_has_known_fraud": "по получателю были сообщения о фроде",
    "subj_known_fraud_rate_7d": "высокая доля сообщений о фроде по получателю",
    "recipient_tenure_days": "недавно открытый счёт получателя", "recipient_external": "получатель в другом банке",
    "out_growth": "сумма выросла к прошлому переводу", "out_up_streak": "серия растущих переводов",
    "out_gap_days": "интервал с прошлого перевода", "out_sum_14d": "большой объём переводов за 14 дней",
    "inv_cnt_14d": "платежи на инвестплатформы", "inv_foreign_14d": "платежи на зарубежные инвестплатформы",
    "tx_type": "тип операции", "channel": "канал", "segment": "сегмент клиента", "age_band": "возраст клиента",
    "mcc_group": "категория мерчанта",
}


def load(data):
    tx = pd.read_parquet(f"{data}/transactions.parquet")
    clients = pd.read_parquet(f"{data}/clients.parquet")
    labels = pd.read_parquet(f"{data}/labels.parquet")
    watchlist = pd.read_csv(f"{data}/watchlist.csv", parse_dates=["listed_ts"])
    aux = {k: pd.read_parquet(f"{data}/{k}.parquet") for k in
           ["sim_events", "biometric_checks", "disputes", "applications", "employee_actions", "atm_events"]}
    tx, X = V.features(tx, clients, watchlist, aux, labels)
    lab = tx[["tx_id"]].merge(labels[["tx_id", "report_ts", "fraud_type"]], on="tx_id", how="left")
    return tx, X, lab


def to_numeric(X):
    """Категориальные признаки как целочисленные коды: так модель переводится в ONNX."""
    Xn = X.copy()
    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    maps = {}
    for c in cats:
        maps[c] = list(X[c].cat.categories)
        Xn[c] = X[c].cat.codes.astype(float).replace(-1, np.nan)
    return Xn.astype(float), cats, maps


def reasons(contrib, cols, values, k=3):
    """Топ-k признаков, сильнее всего повысивших скор операции."""
    order = np.argsort(-contrib)[:k]
    out = []
    for j in order:
        if contrib[j] <= 0:
            break
        out.append({"feature": cols[j], "reason": NAMES.get(cols[j], cols[j]),
                    "value": None if pd.isna(values[j]) else round(float(values[j]), 3),
                    "shap": round(float(contrib[j]), 3)})
    return out


def latency(fn, rows, repeat=2000):
    times = []
    for i in range(repeat):
        x = rows[i % len(rows): i % len(rows) + 1]
        t = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t) * 1000)
    t = np.array(times[100:])             # первые вызовы не считаем (прогрев)
    return {"p50_ms": round(float(np.percentile(t, 50)), 3), "p99_ms": round(float(np.percentile(t, 99)), 3),
            "mean_ms": round(float(t.mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--review-rate", type=float, default=0.0035, help="доля операций с отказом или ручной проверкой")
    a = ap.parse_args()

    tx, X, lab = load(a.data)
    Xn, cats, _ = to_numeric(X)
    t0 = tx["ts"].min().normalize()
    day = (tx["ts"] - t0).dt.days.values
    tr, te = day < 30, day >= 60
    y_known = (lab["report_ts"].notna() & (lab["report_ts"] <= t0 + pd.Timedelta(days=60))).astype(int).values
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                               verbose=-1, random_state=1)
    model.fit(Xn[tr], y_known[tr], categorical_feature=cats)
    booster = model.booster_
    cols = list(Xn.columns)

    # 1. SHAP
    Xte = Xn[te]
    score = model.predict_proba(Xte)[:, 1]
    k = max(1, int(len(score) * a.review_rate))
    top = np.argsort(-score)[:k]
    # глобальная важность по случайной выборке из 50 000 операций: расчёт по всем операциям долгий
    sample = np.random.default_rng(1).choice(len(Xte), min(50000, len(Xte)), replace=False)
    cs = booster.predict(Xte.iloc[sample], pred_contrib=True)          # последний столбец: базовое значение
    glob = pd.Series(np.abs(cs[:, :-1]).mean(axis=0), index=cols).sort_values(ascending=False)
    contrib = np.zeros((len(Xte), len(cols) + 1))
    contrib[top] = booster.predict(Xte.iloc[top], pred_contrib=True)
    ft = lab.loc[te, "fraud_type"].values
    tids = tx.loc[te, "tx_id"].values
    vals = Xte.values
    expl = [{"tx_id": tids[i], "score": round(float(score[i]), 4), "fraud_type": ft[i] if pd.notna(ft[i]) else "",
             "reasons": reasons(contrib[i, :-1], cols, vals[i])} for i in top]
    pd.DataFrame([{"tx_id": e["tx_id"], "score": e["score"], "fraud_type": e["fraud_type"],
                   **{f"reason_{j + 1}": (r["reason"] if j < len(e["reasons"]) else "")
                      for j, r in enumerate(e["reasons"] + [{}] * (3 - len(e["reasons"])))}} for e in expl]) \
        .to_csv(f"{a.data}/explanations.csv", index=False)
    # самые частые первые причины по видам мошенничества
    first = pd.DataFrame([{"t": e["fraud_type"] or "легитимная", "r": e["reasons"][0]["reason"] if e["reasons"] else ""}
                          for e in expl])
    by_type = {t: g["r"].value_counts().head(2).to_dict() for t, g in first.groupby("t")}
    # проверка: сумма SHAP плюс базовое значение равна сырому скору модели
    raw = booster.predict(Xte.iloc[sample[:1000]], raw_score=True)
    shap_ok = float(np.abs(cs[:1000].sum(axis=1) - raw).max())

    # 2. ONNX
    import onnxmltools
    import onnxruntime as ort
    from onnxmltools.convert.common.data_types import FloatTensorType
    onx = onnxmltools.convert_lightgbm(booster, initial_types=[("x", FloatTensorType([None, len(cols)]))],
                                       target_opset=15, zipmap=False)
    path = f"{a.data}/model.onnx"
    with open(path, "wb") as fh:
        fh.write(onx.SerializeToString())
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    xs = Xte.values.astype(np.float32)
    onnx_p = sess.run(None, {inp: xs[:20000]})[1][:, 1]
    lgb_p = model.predict_proba(Xte[:20000])[:, 1]
    diff = float(np.abs(onnx_p - lgb_p).max())

    # 3. Задержка одной операции
    rows64 = Xte.values[:5000]
    lat_lgb = latency(lambda x: booster.predict(x, num_threads=1), rows64)
    lat_onnx = latency(lambda x: sess.run(None, {inp: x}), xs[:5000])

    res = {
        "features": len(cols), "trees": booster.num_trees(),
        "shap_check_max_abs_error": round(shap_ok, 6),
        "global_importance_mean_abs_shap": {NAMES.get(c, c) + f" ({c})": round(float(v), 4) for c, v in glob.head(15).items()},
        "explained_operations": len(expl), "explained_frauds": int(sum(bool(e["fraud_type"]) for e in expl)),
        "top_first_reasons_by_type": by_type,
        "examples": expl[:3],
        "onnx_file": path, "onnx_size_kb": round(len(onx.SerializeToString()) / 1024, 1),
        "onnx_vs_lightgbm_max_abs_diff": round(diff, 7),
        "latency_single_row_lightgbm": lat_lgb, "latency_single_row_onnx": lat_onnx,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    with open(f"{a.data}/explain_serve_report.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
