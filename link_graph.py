"""
Граф связей вокруг операции (ТЗ: граф связей в интерфейсе аналитика, признаки сети FR-49).

Для операции строится окружение только по прошлым событиям (строго до момента операции):
  клиент → его устройства за 30 дней → другие клиенты на этих устройствах;
  клиент → его получатели за 30 дней;
  получатель этой операции → другие плательщики за 7 дней.
Отмечается, что известно банку на момент операции: сообщения о фроде по получателю,
устройство на нескольких клиентах, счёт открыт недавно. Скрытая разметка генератора
(дропперы) передаётся отдельным полем и показывается только в демонстрационном режиме.
"""
import numpy as np
import pandas as pd


class LinkIndex:
    def __init__(self, tx, clients, labels, droppers=None):
        tx = tx[["tx_id", "ts", "client_id", "device_id", "recipient_id", "merchant_id", "tx_type"]].copy()
        tx["subj"] = tx["recipient_id"].fillna(tx["merchant_id"]).where(tx["tx_type"] != "transfer_own")
        tx = tx.sort_values("ts", kind="stable")
        self.t0 = tx["ts"].min().normalize()
        tx["tm"] = ((tx["ts"] - self.t0).dt.total_seconds() / 60).astype(np.int64)
        self.by_client_dev = self._index(tx.dropna(subset=["device_id"]), "client_id", "device_id")
        self.by_dev_client = self._index(tx.dropna(subset=["device_id"]), "device_id", "client_id")
        self.by_client_subj = self._index(tx.dropna(subset=["subj"]), "client_id", "subj")
        self.by_subj_client = self._index(tx.dropna(subset=["subj"]), "subj", "client_id")
        # сообщения о фроде по получателю: когда банк о них узнал
        rep = labels.dropna(subset=["report_ts"]).merge(tx[["tx_id", "subj"]], on="tx_id").dropna(subset=["subj"])
        rep["rm"] = ((rep["report_ts"] - self.t0).dt.total_seconds() / 60).astype(np.int64)
        self.reports = {s: np.sort(g["rm"].values) for s, g in rep.groupby("subj")}
        self.tenure = clients.set_index("client_id")["tenure_days"].to_dict()
        self.droppers = set(droppers or [])

    @staticmethod
    def _index(df, key, val):
        out = {}
        for k, g in df.groupby(key, sort=False):
            out[k] = (g["tm"].values, g[val].values)
        return out

    @staticmethod
    def _window(idx, key, t_from, t_to):
        if key not in idx:
            return np.array([], dtype=object)
        tm, v = idx[key]
        a, b = np.searchsorted(tm, t_from, "left"), np.searchsorted(tm, t_to, "left")
        return v[a:b]

    def around(self, client, subj, device, ts, max_dev=3, max_rec=5, max_peer=5, max_payers=8):
        t = int((ts - self.t0).total_seconds() // 60)
        m30, m7 = t - 30 * 1440, t - 7 * 1440
        nodes, edges = {}, []

        def add(nid, kind, label, **flags):
            if nid not in nodes:
                nodes[nid] = {"id": nid, "k": kind, "l": label, **{k: v for k, v in flags.items() if v}}
            return nid

        def client_flags(c):
            ten = self.tenure.get(c)
            days = None if ten is None else ten + t / 1440
            return {"new": days is not None and days < 60, "dr": c in self.droppers}

        add(client, "client", client, center=True, **client_flags(client))
        # устройства клиента и другие клиенты на них
        devs = pd.unique(self._window(self.by_client_dev, client, m30, t))
        devs = list(devs[-max_dev:]) if len(devs) else []
        if isinstance(device, str) and device not in devs:
            devs = (devs + [device])[-max_dev:]
        for d in devs:
            others = [c for c in pd.unique(self._window(self.by_dev_client, d, 0, t)) if c != client]
            add(d, "device", d, shared=len(others) > 0, cur=d == device)
            edges.append([client, d, "dev"])
            for c in others[:max_peer]:
                add(c, "client", c, **client_flags(c))
                edges.append([c, d, "dev"])
        # получатели клиента за 30 дней
        recs = [s for s in pd.unique(self._window(self.by_client_subj, client, m30, t)) if s != subj][-max_rec + 1:]
        if isinstance(subj, str) and subj:
            recs = recs + [subj]
        for s in recs:
            rep = self.reports.get(s)
            known = int(np.searchsorted(rep, t, "left")) if rep is not None else 0
            add(s, "subject", s, known=known, ext=s.startswith("EXT_"), merch=s.startswith("M"), cur=s == subj,
                dr=s in self.droppers)
            edges.append([client, s, "pay" if s != subj else "this"])
        # другие плательщики получателя этой операции за 7 дней
        if isinstance(subj, str) and subj:
            payers = [c for c in pd.unique(self._window(self.by_subj_client, subj, m7, t)) if c != client]
            for c in payers[-max_payers:]:
                add(c, "client", c, payer=True, **client_flags(c))
                edges.append([c, subj, "pay"])
            nodes[subj]["payers7"] = len(payers)
        return {"nodes": list(nodes.values()), "edges": edges}
