# Security

Do not commit exchange API keys.

Sweep-261 removed a hardcoded third-party API credential from `kucoin btc.py` on HEAD. The value remains in git history. Operator action: rotate and revoke that credential. Do not rewrite history to erase it.

Historical scripts that mention third-party APIs are unmaintained. CI does not install them and does not call exchanges.

Report issues via GitHub on this repository. No bounty program.
