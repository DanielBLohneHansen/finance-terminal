"""The locked screen: the page stands still, and only a panel scrolls when its content is too long.

Wide screens: everything fits the window, and the dashboard is a grid of two by two.
Phones: the search and the page codes stay at the top, the content scrolls below them, and the
dashboard shows one panel at a time, to be swiped sideways.
"""

CSS = """<style>
/* The page itself never scrolls */
[data-testid="stMain"] {overflow: hidden;}
[data-testid="stHeader"] {height: 2.6rem; min-height: 0; background: transparent; pointer-events: none;}
[data-testid="stHeader"] * {pointer-events: auto;}
.stMainBlockContainer {box-sizing: border-box; height: 100vh; height: 100dvh; padding: .45rem 1rem .3rem; max-width: none;}
.stMainBlockContainer > .stVerticalBlock {height: 100%; gap: .35rem; flex-wrap: nowrap;}
.stMainBlockContainer .stVerticalBlock {gap: .45rem;}
.stMainBlockContainer > .stVerticalBlock > * {flex: 0 0 auto;}

/* The body takes what is left. Its last part, usually tabs, fills it */
.stMainBlockContainer > .stVerticalBlock > :has(> .st-key-body) {
  flex: 1 1 0; min-height: 0; overflow: hidden;}
.st-key-body {height: 100%; overflow-y: auto; overflow-x: hidden; flex-wrap: nowrap;
  scrollbar-width: thin;}
.st-key-body > * {flex-shrink: 0;}
.st-key-body > .stTabs {flex: 1 1 0; min-height: 15rem;}
.st-key-body > .stTabs > div {height: 100%; display: flex; flex-direction: column;}
.st-key-body > .stTabs > div > [role="tablist"] {flex: 0 0 auto;}
.st-key-body > .stTabs > div > [role="tabpanel"] {flex: 1 1 0; min-height: 0; overflow-y: auto;
  overflow-x: hidden; padding: .5rem 0 0; scrollbar-width: thin;}
.st-key-body > .stTabs > div > [role="tabpanel"][inert],
.st-key-body > .stTabs > div > [role="tabpanel"][hidden] {display: none;}
.st-key-body > .stTabs [role="tabpanel"] > .stVerticalBlock {height: 100%; flex-wrap: nowrap;}
.st-key-body > .stTabs [role="tabpanel"] > .stVerticalBlock > * {flex-shrink: 0;}

/* Smaller type and less air, as in a terminal */
[data-testid="stMarkdownContainer"] {margin-bottom: 0 !important;}
.stMarkdown p {margin-bottom: .15rem;}
h1, h2, h3 {color: #ff9f1a !important; font-size: 1.05rem !important; padding: 0 !important;}
[data-testid="stMetricValue"] {font-size: 1.15rem; white-space: normal;}
[data-testid="stMetricLabel"] {min-height: 0;}
[data-testid="stMetricLabel"] p, [data-testid="stWidgetLabel"] p {font-size: .78rem;}
[data-testid="stAlertContainer"] {padding: .35rem .8rem; min-height: 0;}
[data-testid="stAlertContainer"] p {margin: 0;}
[data-testid="stCaptionContainer"] {margin-bottom: 0 !important;}
[data-testid="stCaptionContainer"] p {font-size: .78rem; margin-bottom: .2rem;}
.st-key-top {padding-right: 9rem; flex-wrap: nowrap;}
.st-key-codes button {min-height: 0; padding: .15rem .7rem;}

/* The dashboard */
.st-key-body:has(> * > .st-key-home) {overflow: hidden;}
.st-key-body > :has(> .st-key-home) {flex: 1 1 0; min-height: 0;}
.st-key-home {display: grid; height: 100%; grid-template: 1fr 1fr / 1fr 1fr; gap: .5rem;}
.st-key-home > * {min-height: 0; min-width: 0; height: 100%;}
.st-key-home [class*="st-key-panel_"] {height: 100%; overflow-y: auto; overflow-x: hidden;
  padding: .5rem .8rem; flex-wrap: nowrap; scrollbar-width: thin;}
.st-key-home [class*="st-key-panel_"] > * {flex-shrink: 0;}
.st-key-home .st-key-panel_Price > :has(.stPlotlyChart) {flex: 1 1 0; min-height: 9rem;}

@media (max-width: 820px), (max-height: 480px) {
  .stMainBlockContainer {padding: .4rem .6rem .2rem;}
  .st-key-top {padding-right: 0; flex-wrap: wrap;}
  .st-key-top h1 {padding-right: 6rem !important;}
  .st-key-codes {flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none;}
  .st-key-codes > * {flex-shrink: 0;}
  /* With less height the tabs grow with their content, and the whole body scrolls as one */
  .st-key-body > .stTabs {flex: 0 0 auto;}
  .st-key-body > .stTabs > div, .st-key-body > .stTabs [role="tabpanel"] > .stVerticalBlock {height: auto;}
  .st-key-body > .stTabs > div > [role="tabpanel"] {flex: 0 0 auto; overflow: visible;}
  [class*="st-key-metrics_"] > * {flex: 1 1 40% !important;}
  /* Two fields side by side, charts and tables one by one */
  .st-key-body [data-testid="stColumn"]:has(.stNumberInput, .stSlider):not(:has(.stPlotlyChart, .stDataFrame)) {
    min-width: calc(50% - 1rem); flex: 1 1 calc(50% - 1rem);}
  [data-testid="stAlertContainer"] p {font-size: .78rem;}
  .st-key-title .stVerticalBlock {gap: .1rem .8rem;}
  .st-key-home {grid-template: 1fr / repeat(4, 94%); overflow-x: auto; overflow-y: hidden;
    scroll-snap-type: x mandatory;}
  .st-key-home > * {scroll-snap-align: start;}
}
</style>"""
