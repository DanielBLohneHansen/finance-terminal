# Security

The app needs no account, password or API key, and it stores nothing about you. Your portfolio lives only in the browser session and is gone when you close it.

| Risk | What the app does |
| --- | --- |
| Others on the network open the app on your machine | Start it with `--server.address localhost`, as in the README. |
| Strangers use the online version | There is nothing to log in to, no data about visitors and no keys. Each visitor gets a separate session, text fields and lists are limited, and so is the cache. |
| Odd or harmful input | Tickers must match a fixed pattern, lists and text fields have a maximum length. |
| Harmful text in news or reports | Shown as plain text, never as HTML or formatting. Only `https` links are kept. |
| Huge or redirected downloads | The app's own downloads only use `https`, do not follow redirects and stop at 60 MB. |
| Hidden instructions to the AI in a source | The model has no tools and no network access through the app. It can only return text, which is shown without HTML or hidden links. Numbers that are not in the sources are flagged. |
| A changed AI model | FinBERT is locked to one exact version and loaded as ONNX, which does not run Python code. |
| Vulnerable packages | Checked with `pip-audit` on every change and every week, and Dependabot suggests updates. |

Prices, accounts and headlines that have been looked up are saved in a temporary folder on the machine that runs the app (at most 500 files, no code and nothing about who looked). The files are read as plain data.

What leaves the machine that runs the app: the tickers and names you look up go to Yahoo Finance and Oslo Børs, and currencies and countries to the yield sources. Report and portfolio explanations stay on that machine, unless you point `OLLAMA_HOST` to another one.

Found something? Use **Report a vulnerability** under the Security tab instead of a public issue.
