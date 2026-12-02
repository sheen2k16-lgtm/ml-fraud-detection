"""
Генератор синтетических данных для MVP ML-антифрода (этап 1, без интеграций).
Покрывает все 17 видов мошенничества из ТЗ (раздел 4.9) и дополнительные источники
данных из раздела 4.10. Все данные вымышленные; идентификаторы вида C000001, DEV0000001.

Файлы в папке --out:
  transactions.parquet     операции (то, что видит модель в момент операции)
  labels.parquet           метки фрода по операциям с датой поступления сообщения
  clients.parquet          клиенты
  sim_events.parquet       замены SIM-карт (FR-42)
  biometric_checks.parquet проверки биометрии (FR-44)
  disputes.parquet         споры клиентов по операциям с меткой ложного спора (FR-45)
  applications.parquet     заявки на открытие счёта с меткой мошенничества (FR-46)
  employee_actions.parquet действия сотрудников с меткой внутреннего мошенничества (FR-47)
  atm_events.parquet       события мониторинга банкоматов с меткой атаки (FR-48)
  watchlist.csv            подозреваемые получатели с датой включения (аналог Антифрод-центра)
  truth_droppers.csv       скрытая истина о дропперах, только для оценки
  sample_transactions.csv  первые 5 000 операций
  generation_report.json   параметры и статистика

Запуск: python generate.py --out data --seed 42
"""
import argparse
import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

CITIES = ["Алматы", "Астана", "Шымкент", "Караганда", "Актобе", "Атырау", "Павлодар", "Усть-Каменогорск", "Костанай", "Тараз"]
CITY_P = np.array([0.28, 0.22, 0.10, 0.07, 0.06, 0.06, 0.05, 0.06, 0.05, 0.05])
MCC = ["grocery", "restaurant", "fuel", "pharmacy", "clothing", "electronics", "travel", "online_services", "marketplace"]
MCC_P = np.array([0.34, 0.14, 0.10, 0.07, 0.08, 0.05, 0.03, 0.09, 0.10])
FOREIGN = ["TR", "AE", "CN", "RU", "GE", "US", "KG", "UZ", "CY", "SC"]
SEGMENTS = ["mass", "affluent", "vip"]
SEG_P = [0.85, 0.12, 0.03]
SEG_SCALE = {"mass": 1.0, "affluent": 2.6, "vip": 7.0}
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
AGE_P = [0.12, 0.27, 0.24, 0.17, 0.12, 0.08]
ATM_PER_CITY = 40

# тип операции: канал, медиана суммы для сегмента mass, sigma логнормали, доля в потоке
TX_TYPES = {
    "pos":             ("pos",    6_000,  0.9, 0.38),
    "qr_payment":      ("mobile", 5_000,  0.9, 0.07),
    "ecom":            ("web",    9_000,  1.0, 0.11),
    "atm_withdrawal":  ("atm",   30_000,  0.7, 0.07),
    "p2p_phone":       ("mobile", 15_000, 1.1, 0.20),
    "transfer_own":    ("mobile", 50_000, 1.0, 0.05),
    "payment_utility": ("mobile", 12_000, 0.6, 0.12),
}
TX_MIX = np.array([v[3] for v in TX_TYPES.values()])
TX_MIX = TX_MIX / TX_MIX.sum()

# виды мошенничества по операциям и их доли среди эпизодов (ориентир: топ-5 Антифрод-центра)
SCENARIOS = {
    "fake_shop": 0.20, "phone_scam": 0.18, "investment_scam": 0.12, "messenger_friend": 0.08,
    "credit_fraud": 0.07, "account_takeover": 0.06, "sim_swap": 0.04, "remote_access": 0.05,
    "deepfake_biometric": 0.03, "card_theft": 0.05, "atm_skimming": 0.04, "cnp_ecom": 0.05, "qr_substitution": 0.03,
}
SCEN_NAMES = list(SCENARIOS)
SCEN_P = np.array(list(SCENARIOS.values()))
SCEN_P = SCEN_P / SCEN_P.sum()

_h = np.array([0.4, 0.2, 0.1, 0.1, 0.2, 0.6, 1.5, 3, 4.5, 5.5, 6, 6.5, 7, 6.5, 6, 6, 6.2, 6.8, 7.5, 7.5, 6.5, 5, 3, 1.4])
HOUR_P = _h / _h.sum()


def lognormal(rng, median, sigma, size=None):
    return np.exp(np.log(median) + sigma * rng.standard_normal(size))


def aux_journals_v2(args, tx, labels, cid, is_dropper, home, cities, all_atms, T0, D, disputes, employees, atm_events):
    """Дополнительные журналы, версия 2: ложные споры похожи на честные, инсайдеров и атак больше,
    легитимный «шум» похож на мошенничество. Отдельный генератор случайных чисел: операции,
    метки и список подозреваемых не меняются."""
    r = np.random.default_rng(args.seed + 1000)
    N = len(cid)

    def t_at(day, hour, minute=None):
        minute = int(r.integers(0, 60)) if minute is None else minute
        return T0 + pd.Timedelta(days=int(day), hours=int(hour), minutes=minute, seconds=int(r.integers(0, 60)))

    def delay_days(n):        # срок до спора как у сообщений о фроде: логнормальный, медиана 12 дней
        return np.clip(lognormal(r, 12, 0.9, n), 1, 120)

    # споры: настоящие (по сообщённому фроду) оставляем; ложные и честные «не получил товар» пересоздаём
    genuine = disputes[(disputes["is_false_dispute"] == 0) & (disputes["reason"] == "not_authorized")]
    card_types = ["pos", "ecom", "atm_withdrawal", "qr_payment"]
    legit = tx[(tx["is_fraud"] == 0) & tx["tx_type"].isin(card_types)]
    abusers = r.choice(np.where(~is_dropper)[0], int(N * 0.015), replace=False)
    pool = legit[legit["client_id"].isin(cid[abusers])]
    picks = pd.concat([g.sample(min(len(g), int(r.integers(1, 4))), random_state=int(r.integers(0, 1e9)))
                       for _, g in pool.groupby("client_id")])
    reason = np.where(picks["tx_type"].isin(["pos", "ecom"]) & (r.random(len(picks)) < 0.3), "goods_not_received", "not_authorized")
    false = pd.DataFrame({"tx_id": picks["tx_id"].values, "client_id": picks["client_id"].values,
                          "dispute_ts": picks["ts"].values + pd.to_timedelta(delay_days(len(picks)), unit="D"),
                          "reason": reason, "is_false_dispute": 1})
    honest_tx = legit[legit["tx_type"].isin(["pos", "ecom"])].sample(400, random_state=args.seed + 1)
    honest = pd.DataFrame({"tx_id": honest_tx["tx_id"].values, "client_id": honest_tx["client_id"].values,
                           "dispute_ts": honest_tx["ts"].values + pd.to_timedelta(delay_days(len(honest_tx)), unit="D"),
                           "reason": "goods_not_received", "is_false_dispute": 0})
    disputes = pd.concat([genuine, false, honest], ignore_index=True)
    disputes = disputes[disputes["dispute_ts"] < T0 + pd.Timedelta(days=D + 120)].reset_index(drop=True)

    # сотрудники: ещё 12 инсайдеров в разных городах с обычной работой и умеренным мошенничеством,
    # и 10 аудиторов с легитимными массовыми просмотрами днём
    rows = []
    for e in range(400, 412):
        city = str(r.choice(cities))
        for _ in range(int(r.integers(100, 300))):
            rows.append({"ts": t_at(r.integers(0, D), r.integers(9, 19)), "employee_id": f"E{e:04d}", "branch_city": city,
                         "action": str(r.choice(["view_client", "change_limit", "unblock_card", "reissue_card", "change_phone"],
                                                p=[0.7, 0.1, 0.08, 0.08, 0.04])),
                         "client_id": cid[int(r.integers(0, N))], "is_fraud": 0})
        for _ in range(int(r.integers(2, 6))):      # серии мошеннических просмотров: несколько дней, по 5–15 клиентов
            day = int(r.integers(0, D))
            evening = r.random() < 0.4
            for _ in range(int(r.integers(5, 16))):
                hour = int(r.integers(18, 23)) if evening else int(r.integers(9, 19))
                rows.append({"ts": t_at(day, hour), "employee_id": f"E{e:04d}", "branch_city": city, "action": "view_client",
                             "client_id": cid[int(r.integers(0, N))], "is_fraud": 1})
        for _ in range(int(r.integers(1, 4))):
            rows.append({"ts": t_at(r.integers(0, D), r.integers(9, 21)), "employee_id": f"E{e:04d}", "branch_city": city,
                         "action": "change_phone", "client_id": cid[int(r.integers(0, N))], "is_fraud": 1})
    for e in range(420, 430):
        city = str(r.choice(cities))
        for _ in range(int(r.integers(3, 8))):       # проверки: 50–150 просмотров за день
            day = int(r.integers(0, D))
            for _ in range(int(r.integers(50, 150))):
                rows.append({"ts": t_at(day, r.integers(9, 19)), "employee_id": f"E{e:04d}", "branch_city": city,
                             "action": "view_client", "client_id": cid[int(r.integers(0, N))], "is_fraud": 0})
    employees = pd.concat([employees, pd.DataFrame(rows)], ignore_index=True)

    # банкоматы: ещё 30 атак с вариациями порядка, времени и состава; ночные работы инженеров с теми же событиями
    rows = []
    for _ in range(30):
        term, d0 = str(r.choice(all_atms)), int(r.integers(0, D))
        h0 = int(r.choice([0, 1, 2, 3, 4, 5])) if r.random() < 0.8 else int(r.integers(6, 24))
        kind = str(r.choice(["jackpotting", "black_box"]))
        base = ["service_mode", "unknown_usb_device"] if kind == "jackpotting" else ["tamper_sensor", "dispenser_reconnected"]
        seq = [e for e in base if r.random() < 0.8] + ["dispense_without_transaction"] * int(r.integers(1, 4))
        if r.random() < 0.3:
            r.shuffle(seq)
        minute = 0
        for e in seq:
            rows.append({"ts": t_at(d0, h0, minute=min(59, minute)), "terminal_id": term, "event_type": e,
                         "is_attack": 1, "attack_type": kind})
            minute += int(r.integers(2, 15))
    for _ in range(60):
        term, d0 = str(r.choice(all_atms)), int(r.integers(0, D))
        h0 = int(r.choice([0, 1, 2, 3, 4, 22, 23]))
        seq = ["service_mode", "unknown_usb_device", "dispense_without_transaction"]  # тестовая выдача после обновления ПО
        minute = 0
        for e in seq:
            if r.random() < 0.85:
                rows.append({"ts": t_at(d0, h0, minute=min(59, minute)), "terminal_id": term, "event_type": e,
                             "is_attack": 0, "attack_type": None})
            minute += int(r.integers(2, 15))
    atm_events = pd.concat([atm_events, pd.DataFrame(rows)], ignore_index=True).sort_values("ts").reset_index(drop=True)
    return disputes, employees, atm_events


def build(args):
    rng = np.random.default_rng(args.seed)
    start = datetime(2026, 9, 1)
    T0 = pd.Timestamp(start)
    N, D = args.clients, args.days

    def ts(day, hour, minute=None, second=None):
        minute = int(rng.integers(0, 60)) if minute is None else minute
        second = int(rng.integers(0, 60)) if second is None else second
        return T0 + pd.Timedelta(days=int(day), hours=int(hour), minutes=minute, seconds=second)

    # ---------------- клиенты ----------------
    cid = np.array([f"C{i:06d}" for i in range(N)])
    seg = rng.choice(SEGMENTS, N, p=SEG_P)
    age = rng.choice(AGE_BANDS, N, p=AGE_P)
    home = rng.choice(CITIES, N, p=CITY_P)
    tenure = rng.integers(30, 3650, N)
    rate = lognormal(rng, 1.1, 0.6, N)
    night_owl = rng.random(N) < 0.06
    phone = np.array([f"PH{i:07d}" for i in range(N)])
    dev1 = np.array([f"DEV{i:07d}" for i in range(N)])
    os_ = rng.choice(["android", "ios"], N, p=[0.62, 0.38])
    dev_change_day = np.where(rng.random(N) < 0.08, rng.integers(5, D - 5, N), -1)
    dev2 = np.array([f"DEV{N + i:07d}" for i in range(N)])
    address = np.array([f"ADDR{i:06d}" for i in range(N)])

    # дропперы: группы 2–4 аккаунта с общими телефонами, устройствами и адресами
    n_drop = max(8, int(N * args.dropper_share))
    drop_idx = rng.choice(N, n_drop, replace=False)
    is_dropper = np.zeros(N, bool)
    is_dropper[drop_idx] = True
    drop_group = np.full(N, -1)
    i, g = 0, 0
    while i < n_drop:
        members = drop_idx[i:i + int(rng.integers(2, 5))]
        for m in members:
            drop_group[m] = g
            if rng.random() < 0.7:
                phone[m] = phone[members[0]]
            if rng.random() < 0.6:
                dev1[m] = dev1[members[0]]
            if rng.random() < 0.5:
                address[m] = address[members[0]]
        g += 1
        i += len(members)
    tenure[is_dropper] = rng.integers(5, 120, n_drop)
    rate[is_dropper] *= 0.3
    age[is_dropper] = rng.choice(["18-24", "25-34"], n_drop, p=[0.6, 0.4])

    # ротация дропперов: каждый счёт работает ограниченное время, затем бросается или блокируется;
    # при --dropper-life 0 все дропперы активны весь период (поведение первой версии набора)
    rot = args.dropper_life > 0
    n_ext = max(10, n_drop * 5) if rot else max(10, n_drop)
    ext_droppers = np.array([f"EXT_{N * 3 + i:06d}" for i in range(n_ext)])
    ext_legit = np.array([f"EXT_{i:06d}" for i in range(N * 3)])
    drop_internal = cid[is_dropper]

    def life_windows(n):
        life = np.clip(lognormal(rng, args.dropper_life, 0.5, n), 2, 45)
        begin = rng.uniform(-0.5 * life, D, n)
        return begin, begin + life

    if rot:
        # счёт дроппера открывается за 2–14 дней до начала работы, в том числе внутри периода
        # (отрицательный tenure_days: счёт открыт после 01.09.2026)
        reg_day = rng.uniform(-30, D - 10, len(drop_internal))
        tenure[is_dropper] = np.floor(-reg_day).astype(int)
        int_begin = reg_day + rng.uniform(2, 14, len(drop_internal))
        int_end = int_begin + np.clip(lognormal(rng, args.dropper_life, 0.5, len(drop_internal)), 2, 45)
        ext_begin, ext_end = life_windows(len(ext_droppers))

    # новые легитимные клиенты: открывают счёт внутри периода, чтобы малый стаж не означал дроппера
    new_legit = args.new_clients_share > 0
    if new_legit:
        newc = rng.choice(np.where(~is_dropper)[0], int(N * args.new_clients_share), replace=False)
        tenure[newc] = -rng.integers(0, D - 5, len(newc))

    clients = pd.DataFrame({"client_id": cid, "segment": seg, "age_band": age, "home_city": home,
                            "tenure_days": tenure, "phone_id": phone, "primary_os": os_,
                            "registration_date": [start - timedelta(days=int(t)) for t in tenure]})

    # банкоматы и любимые банкоматы клиентов
    atms = {c: [f"ATM_{ci:02d}_{k:03d}" for k in range(ATM_PER_CITY)] for ci, c in enumerate(CITIES)}
    fav_atm = np.array([[atms[home[n]][int(x)] for x in rng.integers(0, ATM_PER_CITY, 3)] for n in range(N)])

    contacts = []
    for n in range(N):
        k = int(rng.integers(3, 9))
        mix = np.where(rng.random(k) < 0.55, cid[rng.choice(N, k)], ext_legit[rng.choice(len(ext_legit), k)])
        contacts.append(mix)
    investors = rng.random(N) < 0.05          # легитимные инвесторы (брокер в РК)

    # ---------------- легитимные операции ----------------
    n_tx = rng.poisson(rate * D)
    owner = np.repeat(np.arange(N), n_tx)
    T = owner.size
    day = rng.integers(0, D, T)
    hr = rng.choice(np.arange(24), size=T, p=HOUR_P)
    flip = night_owl[owner] & (rng.random(T) < 0.25)
    hr = np.where(flip, rng.choice([0, 1, 2, 3, 23], size=T), hr)
    names = list(TX_TYPES)
    ttype = rng.choice(names, T, p=TX_MIX)
    chan = np.array([TX_TYPES[t][0] for t in ttype], dtype=object)
    med = np.array([TX_TYPES[t][1] for t in ttype]) * np.array([SEG_SCALE[s] for s in seg[owner]])
    sig = np.array([TX_TYPES[t][2] for t in ttype])
    amount = np.round(np.exp(np.log(med) + sig * rng.standard_normal(T)), -1)
    big = (ttype == "p2p_phone") & (rng.random(T) < args.legit_big_share)
    amount[big] = np.round(amount[big] * rng.uniform(3, 25, big.sum()), -2)
    big_atm = (ttype == "atm_withdrawal") & (rng.random(T) < 0.05)
    amount[big_atm] = np.round(amount[big_atm] * rng.uniform(2, 6, big_atm.sum()), -3)
    chan[(ttype == "ecom") & (rng.random(T) < 0.5)] = "mobile"
    chan[np.isin(ttype, ["p2p_phone", "transfer_own", "payment_utility"]) & (rng.random(T) < 0.15)] = "web"

    city = home[owner].astype(object)
    trip_u = rng.random(N)
    trip_start = rng.integers(0, D - 7, N)
    trip_len = rng.integers(2, 8, N)
    trip_city = rng.choice(CITIES, N, p=CITY_P)
    trip_foreign = rng.choice(FOREIGN[:8], N)
    on_trip = (trip_u[owner] < 0.10) & (day >= trip_start[owner]) & (day < trip_start[owner] + trip_len[owner])
    abroad = on_trip & (trip_u[owner] < 0.02)
    cardp = np.isin(chan, ["pos", "atm"])
    city = np.where(on_trip & ~abroad & cardp, trip_city[owner], city)

    merch = np.isin(ttype, ["pos", "ecom", "qr_payment"])
    mcountry = np.where(merch, "KZ", None).astype(object)
    fe = (ttype == "ecom") & (rng.random(T) < 0.2)
    mcountry[fe] = rng.choice(FOREIGN[:8], fe.sum())
    mcountry = np.where(abroad & (ttype == "pos"), trip_foreign[owner], mcountry)
    city = np.where(abroad & cardp, "abroad", city)
    mcc = np.where(merch, rng.choice(MCC, T, p=MCC_P), None).astype(object)
    inv = (ttype == "ecom") & investors[owner] & (rng.random(T) < 0.3)
    mcc[inv] = "investment"
    merchant_id = np.where(merch, np.char.add("M", rng.integers(0, 4000, T).astype(str)), None).astype(object)

    remote = np.isin(chan, ["mobile", "web"])
    changed = (dev_change_day[owner] >= 0) & (day >= dev_change_day[owner])
    device = np.where(remote, np.where(changed, dev2[owner], dev1[owner]), None).astype(object)
    ip_country = np.where(remote, np.where(abroad, trip_foreign[owner], "KZ"), None).astype(object)
    mob = chan == "mobile"
    call_active = mob & (rng.random(T) < 0.06)
    screen_sharing = mob & (rng.random(T) < 0.005)
    remote_access_app = mob & (rng.random(T) < 0.003)

    terminal = np.full(T, None, dtype=object)
    atm_rows = np.where(chan == "atm")[0]
    for j in atm_rows:
        terminal[j] = fav_atm[owner[j]][rng.integers(0, 3)] if city[j] == home[owner[j]] else \
            (atms[city[j]][rng.integers(0, ATM_PER_CITY)] if city[j] in atms else None)

    recipient = np.full(T, None, dtype=object)
    for j in np.where(ttype == "p2p_phone")[0]:
        c = contacts[owner[j]]
        recipient[j] = c[rng.integers(0, len(c))] if rng.random() < 0.85 else \
            (cid[rng.integers(0, N)] if rng.random() < 0.5 else ext_legit[rng.integers(0, len(ext_legit))])
    own = ttype == "transfer_own"
    recipient[own] = cid[owner[own]]

    legit = pd.DataFrame({
        "client_id": cid[owner], "ts": T0 + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hr, unit="h")
        + pd.to_timedelta(rng.integers(0, 3600, T), unit="s"),
        "tx_type": ttype, "channel": chan, "amount_kzt": amount, "mcc_group": mcc, "merchant_id": merchant_id,
        "merchant_country": mcountry, "city": city, "terminal_id": terminal, "device_id": device,
        "ip_country": ip_country, "call_active": call_active, "screen_sharing": screen_sharing,
        "remote_access_app": remote_access_app, "recipient_id": recipient, "fraud_type": "",
    })

    # легитимные займы (для двойников кредитного фрода нужен фон)
    loan_cl = rng.choice(N, int(N * 0.04), replace=False)
    loans = pd.DataFrame({"client_id": cid[loan_cl],
                          "ts": [ts(int(rng.integers(0, D)), int(rng.integers(9, 21))) for _ in loan_cl],
                          "tx_type": "loan_disbursement", "channel": "mobile",
                          "amount_kzt": np.round(lognormal(rng, 600_000, 0.8, len(loan_cl)), -3),
                          "device_id": [dev1[c] for c in loan_cl], "ip_country": "KZ", "fraud_type": ""})

    # вспомогательные журналы
    sim_rows, bio_rows, emp_rows, atm_ev = [], [], [], []
    # фоновые легитимные замены SIM и проверки биометрии
    for c in rng.choice(N, int(N * 0.01), replace=False):
        sim_rows.append({"phone_id": phone[c], "client_id": cid[c], "ts": ts(int(rng.integers(0, D)), int(rng.integers(9, 20))),
                         "operator_channel": rng.choice(["salon", "online"]), "is_fraud": 0})
    for _, r in loans.iterrows():
        bio_rows.append({"client_id": r["client_id"], "ts": r["ts"] - pd.Timedelta(minutes=int(rng.integers(2, 20))),
                         "purpose": "loan", "liveness_score": round(float(rng.beta(18, 1.5)), 3),
                         "face_match_score": round(float(rng.beta(20, 1.5)), 3), "is_fraud": 0})

    # ---------------- эпизоды мошенничества и легитимные двойники ----------------
    fraud_dev_pool = np.array([f"DEV{2 * N + i:07d}" for i in range(60)])
    victims_pool = np.where(~is_dropper)[0]
    vic_w = np.where(np.isin(age[victims_pool], ["55-64", "65+"]), 3.0, 1.0)
    vic_w /= vic_w.sum()
    newdev = [0]
    qr_fraud_merchants = [f"M{4000 + k}" for k in range(30)]     # подменённые QR: новые «мерчанты»
    skim_terminals = []

    def med_amount(v):
        return 15_000 * SEG_SCALE[seg[v]]

    def own_device(v, d):
        return dev2[v] if (dev_change_day[v] >= 0 and d >= dev_change_day[v]) else dev1[v]

    def other_device(fake):
        if fake:
            newdev[0] += 1
            return f"DEV{3 * N + newdev[0]:07d}"
        return fraud_dev_pool[rng.integers(0, len(fraud_dev_pool))]

    def recip(fake, day):
        if fake:
            return cid[rng.integers(0, N)] if rng.random() < 0.5 else ext_legit[rng.integers(0, len(ext_legit))]
        if not rot:
            return drop_internal[rng.integers(0, len(drop_internal))] if rng.random() < 0.6 \
                else ext_droppers[rng.integers(0, len(ext_droppers))]
        act_i = drop_internal[(int_begin <= day) & (day < int_end)]
        act_e = ext_droppers[(ext_begin <= day) & (day < ext_end)]
        pool = act_i if (rng.random() < 0.6 and len(act_i)) else act_e
        if not len(pool):
            pool = act_i if len(act_i) else ext_droppers
        return pool[rng.integers(0, len(pool))]

    def row(v, t, scen, fake, **kw):
        base = dict(client_id=cid[v], ts=t, tx_type="p2p_phone", channel="mobile", amount_kzt=0.0, mcc_group=None,
                    merchant_id=None, merchant_country=None, city=home[v], terminal_id=None, device_id=None,
                    ip_country=None, call_active=False, screen_sharing=False, remote_access_app=False,
                    recipient_id=None, fraud_type="" if fake else scen)
        base.update(kw)
        return base

    legit_atm = legit[legit["channel"] == "atm"][["client_id", "ts", "terminal_id"]]

    def episode(scen, fake):
        v = int(rng.choice(victims_pool) if fake else rng.choice(victims_pool, p=vic_w))
        d = int(rng.integers(3, D - 1))
        h = int(rng.choice(np.arange(24), p=HOUR_P))
        out = []
        if scen == "fake_shop":
            for k in range(1 if rng.random() < 0.8 else 2):
                out.append(row(v, ts(d, h), scen, fake, amount_kzt=round(float(lognormal(rng, 35_000, 0.7)), -2),
                               device_id=own_device(v, d), ip_country="KZ", recipient_id=recip(fake, d)
                               if not fake else ext_legit[rng.integers(0, len(ext_legit))]))
        elif scen == "phone_scam":
            rs = [recip(fake, d) for _ in range(int(rng.integers(1, 3)))]
            for k in range(int(rng.integers(1, 5))):
                out.append(row(v, ts(d, min(23, h + k // 2)), scen, fake,
                               amount_kzt=round(med_amount(v) * float(lognormal(rng, 4, 0.8)), -2),
                               device_id=own_device(v, d), ip_country="KZ",
                               call_active=bool(rng.random() < (0.15 if fake else 0.5)), recipient_id=rs[k % len(rs)]))
        elif scen == "investment_scam":
            amt = med_amount(v) * float(rng.uniform(1, 3))
            dd = d - int(rng.integers(10, 40)) if d > 45 else d
            growth = float(rng.uniform(1.0, 1.15)) if fake else float(rng.uniform(1.3, 1.8))
            for k in range(int(rng.integers(3, 9))):
                dd = min(D - 1, dd + int(rng.integers(2, 8)))
                if rng.random() < 0.5:
                    out.append(row(v, ts(dd, h), scen, fake, tx_type="ecom", channel="web", amount_kzt=round(amt, -2),
                                   mcc_group="investment", merchant_id=f"M{int(rng.integers(0, 4000))}",
                                   merchant_country="KZ" if fake and rng.random() < 0.7 else str(rng.choice(FOREIGN)),
                                   device_id=own_device(v, dd), ip_country="KZ"))
                else:
                    out.append(row(v, ts(dd, h), scen, fake, amount_kzt=round(amt, -2), device_id=own_device(v, dd),
                                   ip_country="KZ", recipient_id=recip(fake, dd)))
                amt *= growth
        elif scen == "messenger_friend":
            for k in range(int(rng.integers(1, 3))):
                out.append(row(v, ts(d, h), scen, fake, amount_kzt=round(float(lognormal(rng, 40_000, 0.6)), -2),
                               device_id=own_device(v, d), ip_country="KZ", recipient_id=recip(fake, d)))
        elif scen in ("credit_fraud", "deepfake_biometric"):
            loan_amt = round(float(lognormal(rng, 800_000, 0.7)), -3)
            deep = scen == "deepfake_biometric"
            dev = other_device(fake) if deep else own_device(v, d)
            t_loan = ts(d, h)
            live = rng.beta(4, 2) if (deep and not fake) else rng.beta(18, 1.5)
            bio_rows.append({"client_id": cid[v], "ts": t_loan - pd.Timedelta(minutes=int(rng.integers(2, 20))),
                             "purpose": "loan", "liveness_score": round(float(max(live, 0.5)), 3),
                             "face_match_score": round(float(rng.beta(20, 1.5)), 3), "is_fraud": int(deep and not fake)})
            out.append(row(v, t_loan, scen, fake, tx_type="loan_disbursement", amount_kzt=loan_amt, device_id=dev,
                           ip_country="KZ", call_active=bool(not deep and not fake and rng.random() < 0.6),
                           screen_sharing=bool(not deep and not fake and rng.random() < 0.4)))
            left = loan_amt * (0.95 if not fake else rng.uniform(0.2, 0.9))
            for k in range(int(rng.integers(1, 4))):
                part = round(left / 2, -3) if k < 2 else round(left, -3)
                left -= part
                gap = int(rng.integers(5, 180)) if not fake else int(rng.integers(600, 4000))
                out.append(row(v, t_loan + pd.Timedelta(minutes=gap + 30 * k), scen, fake, amount_kzt=part,
                               device_id=dev, ip_country="KZ", recipient_id=recip(fake, d)))
        elif scen in ("account_takeover", "sim_swap"):
            fdev = other_device(fake)
            ipc = "KZ" if rng.random() < 0.75 else str(rng.choice(FOREIGN))
            h0 = int(rng.choice([0, 1, 2, 3, 4, 22, 23])) if rng.random() < (0.2 if fake else 0.6) else h
            t0 = ts(d, h0)
            if scen == "sim_swap":
                sim_rows.append({"phone_id": phone[v], "client_id": cid[v], "ts": t0 - pd.Timedelta(hours=float(rng.uniform(1, 20))),
                                 "operator_channel": rng.choice(["salon", "online"]), "is_fraud": int(not fake)})
            elif not fake and rng.random() < 0.25:     # внутреннее мошенничество: сотрудник меняет телефон клиента
                emp_rows.append({"ts": t0 - pd.Timedelta(hours=float(rng.uniform(2, 48))), "employee_id": f"E{int(rng.integers(0, 3)):04d}",
                                 "branch_city": home[v], "action": "change_phone", "client_id": cid[v], "is_fraud": 1})
            for k in range(int(rng.integers(1, 4))):
                out.append(row(v, t0 + pd.Timedelta(minutes=20 * k), scen, fake, channel=str(rng.choice(["mobile", "web"])),
                               amount_kzt=round(med_amount(v) * float(lognormal(rng, 3, 0.8)), -2),
                               device_id=fdev, ip_country=ipc, recipient_id=recip(fake, d)))
        elif scen == "remote_access":
            for k in range(int(rng.integers(1, 4))):
                out.append(row(v, ts(d, min(23, h + k // 2)), scen, fake,
                               amount_kzt=round(med_amount(v) * float(lognormal(rng, 4, 0.8)), -2),
                               device_id=own_device(v, d), ip_country="KZ", screen_sharing=bool(rng.random() < 0.8),
                               remote_access_app=bool(rng.random() < (0.1 if fake else 0.6)),
                               call_active=bool(rng.random() < (0.1 if fake else 0.4)), recipient_id=recip(fake, d)))
        elif scen == "card_theft":
            c2 = str(rng.choice([c for c in CITIES if c != home[v]]))
            for k in range(int(rng.integers(2, 7))):
                atm = rng.random() < (0.35 if fake else 0.6)
                out.append(row(v, ts(d, min(23, h + k // 3)), scen, fake, tx_type="atm_withdrawal" if atm else "pos",
                               channel="atm" if atm else "pos", city=c2,
                               amount_kzt=round(float(rng.uniform(20_000, 150_000) if atm else rng.uniform(5_000, 120_000)), -2),
                               terminal_id=atms[c2][int(rng.integers(0, ATM_PER_CITY))] if atm else None,
                               mcc_group=None if atm else str(rng.choice(["electronics", "clothing", "fuel", "restaurant"])),
                               merchant_id=None if atm else f"M{int(rng.integers(0, 4000))}",
                               merchant_country=None if atm else "KZ"))
        elif scen == "atm_skimming":
            # общее место компрометации: карты клиентов, снимавших в банкомате X, обналичивают в другом городе
            if fake:
                return episode("card_theft", True)
            term = str(rng.choice(legit_atm["terminal_id"].dropna().unique()))
            used = legit_atm[legit_atm["terminal_id"] == term]
            d0 = int(rng.integers(5, D - 15))
            win = used[(used["ts"] >= T0 + pd.Timedelta(days=d0)) & (used["ts"] < T0 + pd.Timedelta(days=d0 + 7))]
            skim_terminals.append((term, d0))
            atm_ev.append({"ts": T0 + pd.Timedelta(days=d0, hours=float(rng.uniform(0, 5))), "terminal_id": term,
                           "event_type": "tamper_sensor" if rng.random() < 0.4 else "card_reader_error",
                           "is_attack": 1, "attack_type": "skimming"})
            c2 = str(rng.choice(CITIES))
            for cl in win["client_id"].unique()[:8]:
                vi = int(np.where(cid == cl)[0][0])
                dd = min(D - 1, d0 + int(rng.integers(8, 14)))
                for k in range(int(rng.integers(1, 3))):
                    out.append(row(vi, ts(dd, int(rng.integers(0, 24))), scen, False, tx_type="atm_withdrawal",
                                   channel="atm", city=c2, terminal_id=atms[c2][int(rng.integers(0, ATM_PER_CITY))],
                                   amount_kzt=round(float(rng.uniform(30_000, 200_000)), -3)))
        elif scen == "cnp_ecom":
            ctry = str(rng.choice(FOREIGN))
            dev = other_device(fake) if not fake or rng.random() < 0.3 else own_device(v, d)
            for k in range(int(rng.integers(2, 6))):
                out.append(row(v, ts(d, min(23, h + k // 3)), scen, fake, tx_type="ecom", channel="web",
                               amount_kzt=round(float(lognormal(rng, 20_000, 0.8)), -2),
                               mcc_group=str(rng.choice(["electronics", "online_services", "marketplace"])),
                               merchant_id=f"M{int(rng.integers(0, 4000))}", merchant_country=ctry,
                               device_id=dev, ip_country=ctry))
        elif scen == "qr_substitution":
            m = qr_fraud_merchants[int(rng.integers(0, len(qr_fraud_merchants)))] if not fake else f"M{int(rng.integers(0, 4000))}"
            c0 = str(rng.choice(CITIES, p=CITY_P))
            same_city = victims_pool[home[victims_pool] == c0]
            for k in range(int(rng.integers(3, 10))):
                vi = int(rng.choice(same_city))
                out.append(row(vi, ts(min(D - 1, d + k // 5), int(rng.integers(9, 21))), scen, fake, tx_type="qr_payment",
                               amount_kzt=round(float(lognormal(rng, 8_000, 0.7)), -2), mcc_group="grocery",
                               merchant_id=m, merchant_country="KZ", city=c0, device_id=own_device(vi, d), ip_country="KZ"))
        return out

    target = max(80, int(T * args.fraud_rate))
    fraud_rows, produced = [], 0
    while produced < target:
        r = episode(str(rng.choice(SCEN_NAMES, p=SCEN_P)), False)
        fraud_rows += r
        produced += len(r)
    look_rows, produced = [], 0
    while produced < target * args.lookalike_ratio:
        r = episode(str(rng.choice(SCEN_NAMES, p=SCEN_P)), True)
        look_rows += r
        produced += len(r)
    fraud = pd.DataFrame(fraud_rows)
    look = pd.DataFrame(look_rows)

    # вывод денег дропперами
    cash = []
    for _, r in fraud[fraud["recipient_id"].isin(drop_internal)].iterrows():
        dv = int(np.where(cid == r["recipient_id"])[0][0])
        atm = rng.random() < 0.6
        t = r["ts"] + pd.Timedelta(minutes=int(rng.integers(10, 360)))
        cash.append(row(dv, t, "dropper_cashout", False, tx_type="atm_withdrawal" if atm else "p2p_phone",
                        channel="atm" if atm else "mobile", amount_kzt=round(r["amount_kzt"] * float(rng.uniform(0.85, 0.99)), -2),
                        terminal_id=fav_atm[dv][int(rng.integers(0, 3))] if atm else None,
                        device_id=None if atm else dev1[dv], ip_country=None if atm else "KZ",
                        recipient_id=None if atm else ext_droppers[rng.integers(0, len(ext_droppers))]))
    cash = pd.DataFrame(cash)

    tx = pd.concat([legit, loans, look, fraud, cash], ignore_index=True)
    tx = tx[tx["ts"] < T0 + pd.Timedelta(days=D)]
    if rot or new_legit:   # у счёта нет операций до его открытия
        reg_ts = T0 - pd.to_timedelta(pd.Series(tenure, index=cid), unit="D")
        tx = tx[tx["ts"] >= tx["client_id"].map(reg_ts).values]
    for col in ["call_active", "screen_sharing", "remote_access_app"]:
        tx[col] = tx[col].fillna(False).astype(bool)
    tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)
    tx.insert(0, "tx_id", [f"T{i:08d}" for i in range(len(tx))])
    tx["is_fraud"] = (tx["fraud_type"] != "").astype(int)

    # отложенная разметка
    f = tx[tx["is_fraud"] == 1][["tx_id", "ts", "fraud_type", "client_id"]].copy()
    delay = lognormal(rng, 18, 0.9, len(f))
    delay = np.where(f["fraud_type"].isin(["card_theft", "cnp_ecom", "atm_skimming"]), delay * 0.5, delay)
    delay = np.where(f["fraud_type"] == "investment_scam", delay * 2.0, delay)   # жертвы лжеинвестиций узнают поздно
    rep = (rng.random(len(f)) < 0.92) & (delay <= 120)
    f["report_ts"] = pd.to_datetime(np.where(rep, f["ts"] + pd.to_timedelta(delay, unit="D"), pd.NaT))
    labels = f.rename(columns={"ts": "tx_ts"})[["tx_id", "tx_ts", "fraud_type", "report_ts"]]
    labels["is_fraud"] = 1

    # споры: настоящие по сообщённому фроду и ложные (мошенничество самого клиента)
    card_like = labels.merge(tx[["tx_id", "client_id", "tx_type"]], on="tx_id")
    card_like = card_like[card_like["report_ts"].notna() & card_like["tx_type"].isin(["pos", "ecom", "atm_withdrawal", "qr_payment"])]
    disp = [{"tx_id": r.tx_id, "client_id": r.client_id, "dispute_ts": r.report_ts, "reason": "not_authorized",
             "is_false_dispute": 0} for r in card_like.itertuples()]
    abusers = rng.choice(np.where(~is_dropper)[0], int(N * 0.01), replace=False)
    pool = tx[tx["client_id"].isin(cid[abusers]) & tx["tx_type"].isin(["ecom", "pos"]) & (tx["is_fraud"] == 0)]
    for cl, grp in pool.groupby("client_id"):
        for r in grp.sample(min(len(grp), int(rng.integers(1, 4))), random_state=int(rng.integers(0, 1e9))).itertuples():
            disp.append({"tx_id": r.tx_id, "client_id": cl, "dispute_ts": r.ts + pd.Timedelta(days=float(rng.uniform(5, 40))),
                         "reason": str(rng.choice(["not_authorized", "goods_not_received"])), "is_false_dispute": 1})
    honest = tx[(tx["is_fraud"] == 0) & tx["tx_type"].isin(["ecom"])].sample(400, random_state=args.seed)
    for r in honest.itertuples():          # честные споры о неполученном товаре
        disp.append({"tx_id": r.tx_id, "client_id": r.client_id, "dispute_ts": r.ts + pd.Timedelta(days=float(rng.uniform(5, 40))),
                     "reason": "goods_not_received", "is_false_dispute": 0})
    disputes = pd.DataFrame(disp)
    disputes = disputes[disputes["dispute_ts"] < T0 + pd.Timedelta(days=D + 120)]

    # заявки на открытие счёта: клиенты, пришедшие за последние 120 дней; дропперы и подставные лица
    recent = np.where(tenure <= 120)[0]
    legit_recent = recent[~is_dropper[recent]]
    fam = legit_recent[rng.random(len(legit_recent)) < 0.25]          # семья: общий адрес с другим клиентом
    address[fam] = address[rng.choice(legit_recent, len(fam))]
    shared_dev = legit_recent[rng.random(len(legit_recent)) < 0.08]   # общий планшет или телефон в семье
    phone_app = phone.copy()
    sh_ph = legit_recent[rng.random(len(legit_recent)) < 0.06]       # один номер на семью или у пожилого родителя
    phone_app[sh_ph] = phone[rng.choice(legit_recent, len(sh_ph))]
    dev1_app = dev1.copy()
    dev1_app[shared_dev] = dev1[rng.choice(legit_recent, len(shared_dev))]
    young_legit = legit_recent[rng.random(len(legit_recent)) < 0.5]
    age[young_legit] = rng.choice(["18-24", "25-34"], len(young_legit))
    apps = pd.DataFrame({"client_id": cid[recent], "ts": [start - timedelta(days=int(tenure[n])) for n in recent],
                         "channel": rng.choice(["online", "branch"], len(recent), p=[0.7, 0.3]),
                         "device_id": dev1_app[recent], "phone_id": phone_app[recent], "address_id": address[recent],
                         "age_band": age[recent], "city": home[recent], "is_fraud": is_dropper[recent].astype(int)})

    # действия сотрудников: фон и инсайдеры (часть уже добавлена в сценарии захвата)
    for _ in range(N * 3):
        emp_rows.append({"ts": ts(int(rng.integers(0, D)), int(rng.integers(9, 19))), "employee_id": f"E{int(rng.integers(3, 300)):04d}",
                         "branch_city": str(rng.choice(CITIES, p=CITY_P)),
                         "action": str(rng.choice(["view_client", "change_limit", "unblock_card", "reissue_card", "change_phone"],
                                                  p=[0.7, 0.1, 0.08, 0.08, 0.04])),
                         "client_id": cid[int(rng.integers(0, N))], "is_fraud": 0})
    for e in range(300, 320):   # колл-центр с ночными сменами: легитимные ночные просмотры
        for _ in range(int(rng.integers(100, 250))):
            emp_rows.append({"ts": ts(int(rng.integers(0, D)), int(rng.choice([20, 21, 22, 23, 0, 1, 2, 9, 12, 15]))),
                             "employee_id": f"E{e:04d}", "branch_city": "Алматы",
                             "action": str(rng.choice(["view_client", "change_phone", "unblock_card"], p=[0.85, 0.08, 0.07])),
                             "client_id": cid[int(rng.integers(0, N))], "is_fraud": 0})
    for e in range(3):          # инсайдеры дополнительно массово просматривают клиентов, чаще днём
        for _ in range(int(rng.integers(30, 80))):
            emp_rows.append({"ts": ts(int(rng.integers(0, D)), int(rng.choice([20, 21, 22, 10, 11, 14, 15, 16]))), "employee_id": f"E{e:04d}",
                             "branch_city": "Алматы", "action": "view_client", "client_id": cid[int(rng.integers(0, N))], "is_fraud": 1})
        for _ in range(int(rng.integers(150, 400))):
            emp_rows.append({"ts": ts(int(rng.integers(0, D)), int(rng.integers(9, 19))), "employee_id": f"E{e:04d}",
                             "branch_city": "Алматы", "action": "view_client", "client_id": cid[int(rng.integers(0, N))], "is_fraud": 0})
    employees = pd.DataFrame(emp_rows)

    # события банкоматов: фон и атаки (джекпоттинг, «чёрный ящик»)
    all_atms = [a for c in CITIES for a in atms[c]]
    for _ in range(len(all_atms) * D // 3):
        atm_ev.append({"ts": ts(int(rng.integers(0, D)), int(rng.integers(8, 20))), "terminal_id": str(rng.choice(all_atms)),
                       "event_type": str(rng.choice(["cash_load", "service_mode", "card_reader_error", "dispenser_error", "tamper_sensor"],
                                                    p=[0.45, 0.3, 0.12, 0.1, 0.03])), "is_attack": 0, "attack_type": None})
    for _ in range(max(30, int(len(all_atms) * 0.3))):    # ночное обслуживание: легитимные «подозрительные» события
        term, d0, h0 = str(rng.choice(all_atms)), int(rng.integers(0, D)), int(rng.choice([0, 1, 2, 3, 4, 22, 23]))
        for k, e in enumerate(rng.choice(["service_mode", "unknown_usb_device", "dispenser_reconnected", "tamper_sensor",
                                          "dispense_without_transaction"], int(rng.integers(1, 4)), replace=False,
                                         p=[0.3, 0.2, 0.2, 0.1, 0.2])):
            atm_ev.append({"ts": ts(d0, h0, minute=min(59, 7 * k)), "terminal_id": term, "event_type": str(e),
                           "is_attack": 0, "attack_type": None})
    for _ in range(max(3, int(len(all_atms) * 0.01))):
        term, d0, h0 = str(rng.choice(all_atms)), int(rng.integers(0, D)), int(rng.choice([0, 1, 2, 3, 4]))
        kind = str(rng.choice(["jackpotting", "black_box"]))
        seq = ["service_mode", "unknown_usb_device", "dispense_without_transaction", "dispense_without_transaction"]
        if kind == "black_box":
            seq = ["tamper_sensor", "dispenser_reconnected", "dispense_without_transaction"]
        for k, e in enumerate(seq):
            atm_ev.append({"ts": ts(d0, h0, minute=min(59, 5 * k)), "terminal_id": term, "event_type": e,
                           "is_attack": 1, "attack_type": kind})
    atm_events = pd.DataFrame(atm_ev).sort_values("ts").reset_index(drop=True)

    # список подозреваемых получателей
    fr = tx.loc[tx["is_fraud"] == 1, ["recipient_id", "merchant_id", "tx_id"]].merge(labels[["tx_id", "report_ts"]], on="tx_id")
    fr["subject_id"] = fr["recipient_id"].fillna(fr["merchant_id"].where(fr["merchant_id"].isin(qr_fraud_merchants)))
    fr = fr.dropna(subset=["subject_id", "report_ts"])
    wl = fr.groupby("subject_id")["report_ts"].min().reset_index()
    wl = wl[rng.random(len(wl)) < 0.5]
    wl["listed_ts"] = wl["report_ts"] + pd.to_timedelta(rng.uniform(1, 10, len(wl)), unit="D")
    watchlist = wl[["subject_id", "listed_ts"]].assign(source="antifraud_center_sim")

    if args.aux_v2:
        disputes, employees, atm_events = aux_journals_v2(args, tx, labels, cid, is_dropper, home, CITIES, all_atms,
                                                          T0, D, disputes, employees, atm_events)

    tx_out = tx.drop(columns=["fraud_type", "is_fraud"])
    truth = pd.DataFrame({"client_id": cid[is_dropper], "dropper_group": drop_group[is_dropper]})
    aux = {"sim_events": pd.DataFrame(sim_rows), "biometric_checks": pd.DataFrame(bio_rows), "disputes": disputes,
           "applications": apps, "employee_actions": employees, "atm_events": atm_events}
    return clients, tx_out, labels, watchlist, truth, tx, aux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--clients", type=int, default=10000)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--fraud-rate", type=float, default=0.0012, help="доля операций фрода у жертв (без вывода дропперами)")
    ap.add_argument("--dropper-share", type=float, default=0.006)
    ap.add_argument("--lookalike-ratio", type=float, default=15, help="легитимных двойников на одну операцию фрода")
    ap.add_argument("--legit-big-share", type=float, default=0.04)
    ap.add_argument("--dropper-life", type=float, default=12,
                    help="медиана срока работы счёта дроппера в днях; 0: все дропперы активны весь период (первая версия)")
    ap.add_argument("--aux-v2", type=int, default=1,
                    help="1: дополнительные журналы версии 2 (реалистичнее); 0: как в версиях 1–3")
    ap.add_argument("--new-clients-share", type=float, default=0.05,
                    help="доля легитимных клиентов, открывших счёт внутри периода; 0: таких нет (версии 1 и 2)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    clients, tx, labels, watchlist, truth, full, aux = build(a)
    clients.to_parquet(f"{a.out}/clients.parquet", index=False)
    tx.to_parquet(f"{a.out}/transactions.parquet", index=False)
    labels.to_parquet(f"{a.out}/labels.parquet", index=False)
    for k, v in aux.items():
        v.to_parquet(f"{a.out}/{k}.parquet", index=False)
    watchlist.to_csv(f"{a.out}/watchlist.csv", index=False)
    truth.to_csv(f"{a.out}/truth_droppers.csv", index=False)
    tx.head(5000).to_csv(f"{a.out}/sample_transactions.csv", index=False)
    rep = {
        "params": vars(a), "clients": int(len(clients)), "droppers": int(len(truth)), "transactions": int(len(tx)),
        "fraud_transactions": int(full["is_fraud"].sum()),
        "fraud_share_count_pct": round(100 * full["is_fraud"].mean(), 4),
        "fraud_share_value_pct": round(100 * full.loc[full.is_fraud == 1, "amount_kzt"].sum() / full["amount_kzt"].sum(), 4),
        "fraud_by_type": full.loc[full.is_fraud == 1, "fraud_type"].value_counts().to_dict(),
        "labels_reported_pct": round(100 * labels["report_ts"].notna().mean(), 2),
        "watchlist_size": int(len(watchlist)),
        "aux_tables": {k: {"rows": int(len(v)), "positives": int(v.filter(regex="is_fraud|is_false_dispute|is_attack").sum().sum())}
                       for k, v in aux.items()},
        "period": [str(tx["ts"].min()), str(tx["ts"].max())],
    }
    with open(f"{a.out}/generation_report.json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
