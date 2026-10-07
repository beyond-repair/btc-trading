<div align="center">

[![Lifecycle](https://img.shields.io/badge/●_ARCHIVE-64748b?style=for-the-badge&labelColor=0f0f23)](https://github.com/beyond-repair/ADL-Governance)
[![Claim](https://img.shields.io/badge/Claim_0-22c55e?style=for-the-badge&labelColor=0f0f23)](https://github.com/beyond-repair/ADL-Governance/blob/main/docs/CLAIM_VALIDATION.md)
[![Governance](https://img.shields.io/badge/ADL--Governance-7c3aed?style=for-the-badge&labelColor=0f0f23)](https://github.com/beyond-repair/ADL-Governance)

```
LIFECYCLE   ARCHIVE (recommended; GitHub flag false)
CLAIM       0
NOT CLAIMED product · profit · forecast · live execution
```

</div>

> **ARCHIVE QUEUE.** Historical only. Not a product.

---

# btc-trading

**Classification:** ARCHIVED (recommended). GitHub `archived` flag remains false until an operator sets it.
**Claim level:** 0.
**Governance:** [ADL-Governance](https://github.com/beyond-repair/ADL-Governance).
**Sweep:** 261 (2026-10-06).

Historical KuCoin/CSV sketch. **Not** a production trading system. **Not** a verified predictor. **Not** a live-funds bot.

## Demonstrated on disk

| Feature | State |
|---------|-------|
| `BTC-USD.csv` | PRESENT. Inventory check: 366 rows, 2022-06-12 through 2023-06-12, columns Date/Open/High/Low/Close/Adj Close/Volume. File inventory only. |
| `btc_inventory.py` + `tests/test_inventory.py` | PRESENT. Stdlib only. No model. |
| `kucoin btc.py` | PRESENT. Historical. Expects absent `btc_prices.csv`. Uses `np` without importing numpy. Network and training run only under `__main__`. |
| `requirements.txt` | PRESENT. Unpinned. Not installed by CI. Does not list `gym`, `stable_baselines3`, or `requests`. |
| `neural_network.py` / `rl_trading.py` / `api_integration.py` | ABSENT |
| Live exchange execution | UNVERIFIED. Not claimed. |
| GitHub archive flag | false (operator) |

Prior README text that described NN + PPO + CoinAPI workflows as present modules is SUPERSEDED. Those module files are not in this tree.

## Security

A third-party API credential previously assigned in `kucoin btc.py` was removed from HEAD in Sweep-261. It remains in git history. Rotate and revoke. Do not restore it. History was not rewritten.

## Not claimed

- Profitability, alpha, or risk-managed execution
- Model accuracy on out-of-sample data
- Secret-safe historical commits
- Successor relationship to FortiTrade / fantom bots

## Operator path

GitHub-archive when the operator executes `docs/archive_queue.md` in ADL-Governance. Do not delete. Do not rewrite history.

---

<div align="center">

**REWRITE · BUILD · TRANSCEND**

Governing source: [ADL-Governance](https://github.com/beyond-repair/ADL-Governance) · [Claim levels 0–5](https://github.com/beyond-repair/ADL-Governance/blob/main/docs/CLAIM_VALIDATION.md)

</div>
