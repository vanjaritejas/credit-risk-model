"""Shared look for the RiskLens pages: CSS tokens (see DESIGN.md), icons, HTML helper."""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Inter+Tight:wght@600;700&display=swap');
:root {
  --ink:#0e1a2b; --ink-2:#4a5565; --ink-3:#6b7482; --page:#f7f6f2; --surface:#ffffff; --line:#e5e2da;
  --primary:#0b6e4f; --primary-hover:#095c42; --primary-soft:#e6f2ed;
  --low:#0a7d3b; --low-bg:#e7f6ec; --med:#8a5a00; --med-bg:#fff4d6; --high:#b42318; --high-bg:#fdeceb;
  --shadow:0 1px 2px rgba(14,26,43,.06), 0 8px 24px rgba(14,26,43,.06);
}
html, body, .stApp, .stMarkdown, button, input, select, textarea, label { font-family:'Inter', system-ui, -apple-system, sans-serif; }
.block-container { max-width:1120px; padding-top:5.5rem; padding-bottom:2rem; }
header[data-testid="stHeader"] { background:var(--page); }
.rl h1, .rl h2, .rl h3 { font-family:'Inter Tight', 'Inter', sans-serif; color:var(--ink); letter-spacing:-0.02em; margin:0; }
.rl h1, .rl h2, .rl h3, .rl h4 { padding:0 !important; }
.rl [data-testid="stHeaderActionElements"], .rl .anchor-link { display:none !important; }
.rl p { margin-bottom:0; }
.rl-step h3 { margin-bottom:4px !important; }
.rl-lead { margin:18px 0 26px !important; }
.rl-section .sub { margin:10px 0 24px !important; }

/* hero */
.rl-eyebrow { font-size:12px; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:var(--primary); margin-bottom:14px; }
.rl-hero h1 { font-size:52px; line-height:1.05; font-weight:700; max-width:13ch; }
.rl-lead { font-size:18px; line-height:1.55; color:var(--ink-2); margin:18px 0 26px; max-width:46ch; }
.rl-cta { display:flex; gap:12px; flex-wrap:wrap; }
.rl-btn { display:inline-flex; align-items:center; gap:8px; height:48px; padding:0 22px; border-radius:999px;
  font-weight:600; font-size:16px; text-decoration:none !important; transition:background .2s ease-out, border-color .2s; }
.rl-btn.primary { background:var(--primary); color:#fff !important; }
.rl-btn.primary:hover { background:var(--primary-hover); }
.rl-btn.secondary { background:var(--surface); color:var(--ink) !important; border:1px solid var(--line); }
.rl-btn.secondary:hover { border-color:var(--ink-3); }
.rl-btn:focus-visible { outline:3px solid #0b6e4f55; outline-offset:2px; }
.rl-trust { display:flex; flex-wrap:wrap; gap:8px 22px; margin-top:28px; color:var(--ink-2); font-size:14px; }
.rl-trust span { display:inline-flex; align-items:center; gap:7px; }
.rl-trust svg { color:var(--primary); flex:none; }

/* animated preview */
.rl-demo { position:relative; background:var(--surface); border:1px solid var(--line); border-radius:20px;
  box-shadow:var(--shadow); padding:22px; height:404px; overflow:hidden; }
.rl-demo-top { display:flex; justify-content:space-between; align-items:center; font-size:13px; color:var(--ink-3); }
.rl-dots { display:flex; gap:6px; }
.rl-dots i { width:22px; height:4px; border-radius:4px; background:var(--line); display:block; position:relative; overflow:hidden; }
.rl-dots i::after { content:""; position:absolute; inset:0; background:var(--primary); transform:scaleX(0); transform-origin:left; }
.rl-dots i:nth-child(1)::after { animation:dot1 9s infinite; }
.rl-dots i:nth-child(2)::after { animation:dot2 9s infinite; }
.rl-dots i:nth-child(3)::after { animation:dot3 9s infinite; }
@keyframes dot1 { 0%{transform:scaleX(0)} 30%,100%{transform:scaleX(1)} }
@keyframes dot2 { 0%,33%{transform:scaleX(0)} 58%,100%{transform:scaleX(1)} }
@keyframes dot3 { 0%,60%{transform:scaleX(0)} 96%,100%{transform:scaleX(1)} }
.rl-frame { position:absolute; left:22px; right:22px; top:62px; opacity:0; }
.rl-f1 { animation:f1 9s infinite; } .rl-f2 { animation:f2 9s infinite; } .rl-f3 { animation:f3 9s infinite; }
@keyframes f1 { 0%{opacity:0; transform:translateY(8px)} 4%,29%{opacity:1; transform:none} 33%,100%{opacity:0; transform:translateY(-8px)} }
@keyframes f2 { 0%,33%{opacity:0; transform:translateY(8px)} 37%,56%{opacity:1; transform:none} 60%,100%{opacity:0; transform:translateY(-8px)} }
@keyframes f3 { 0%,60%{opacity:0; transform:translateY(8px)} 64%,96%{opacity:1; transform:none} 100%{opacity:0} }
.rl-q { font-size:13px; color:var(--ink-3); margin-bottom:6px; }
.rl-qt { font-family:'Inter Tight',sans-serif; font-size:21px; font-weight:600; color:var(--ink); margin-bottom:16px; }
.rl-chip { display:flex; justify-content:space-between; align-items:center; border:1px solid var(--line); border-radius:12px;
  padding:13px 14px; margin-bottom:9px; font-size:15px; color:var(--ink); background:var(--surface); }
.rl-chip .r { width:18px; height:18px; border-radius:50%; border:2px solid var(--line); }
.rl-chip.pick { animation:pick 9s infinite; }
.rl-chip.pick .r { animation:pickr 9s infinite; }
@keyframes pick { 0%,12%{background:#fff; border-color:var(--line)} 16%,100%{background:var(--primary-soft); border-color:var(--primary)} }
@keyframes pickr { 0%,12%{border-color:var(--line); box-shadow:none} 16%,100%{border-color:var(--primary); box-shadow:inset 0 0 0 4px #fff; background:var(--primary)} }
.rl-tap { position:absolute; width:26px; height:26px; border-radius:50%; background:rgba(14,26,43,.18); right:46px; top:118px;
  opacity:0; animation:tap 9s infinite; }
@keyframes tap { 0%,8%{opacity:0; transform:scale(.6)} 12%{opacity:1; transform:scale(1)} 17%{opacity:0; transform:scale(1.6)} 100%{opacity:0} }
.rl-scan { font-size:15px; color:var(--ink-2); margin:10px 0 14px; }
.rl-bar { height:10px; border-radius:10px; background:#efede7; overflow:hidden; }
.rl-bar b { display:block; height:100%; width:0; background:var(--primary); border-radius:10px; animation:fill 9s infinite; }
@keyframes fill { 0%,36%{width:0} 55%,100%{width:100%} }
.rl-checks { margin-top:18px; font-size:14px; color:var(--ink-2); line-height:2; }
.rl-res-chip { display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px; font-weight:600; font-size:14px; }
.rl-res-chip.low { background:var(--low-bg); color:var(--low); }
.rl-res-chip.medium { background:var(--med-bg); color:var(--med); }
.rl-res-chip.high { background:var(--high-bg); color:var(--high); }
.rl-res-big { font-family:'Inter Tight',sans-serif; font-size:34px; font-weight:700; color:var(--ink); margin:12px 0 6px; }
.rl-res-txt { font-size:15px; color:var(--ink-2); line-height:1.5; }
@media (prefers-reduced-motion: reduce) {
  .rl-frame, .rl-dots i::after, .rl-chip.pick, .rl-chip.pick .r, .rl-bar b, .rl-tap { animation:none !important; }
  .rl-f1, .rl-f2, .rl-tap { display:none; } .rl-f3 { opacity:1; } .rl-dots i::after { transform:scaleX(1); }
}

/* steps */
.rl-steps { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:32px; margin:72px 0 8px; padding-top:32px; border-top:1px solid var(--line); }
.rl-step { display:flex; gap:14px; align-items:flex-start; }
.rl-num { flex:none; width:34px; height:34px; border-radius:50%; border:1.5px solid var(--primary); color:var(--primary);
  display:flex; align-items:center; justify-content:center; font-weight:600; font-size:15px; }
.rl-step h3 { font-size:18px; line-height:1.3; margin-bottom:4px; }
.rl-step p { font-size:15px; color:var(--ink-2); line-height:1.5; margin:0; }

/* sections */
.rl-section { margin-top:72px; scroll-margin-top:84px; }
.rl-section h2 { font-size:32px; line-height:1.15; font-weight:700; }
.rl-section .sub { font-size:17px; color:var(--ink-2); margin:10px 0 24px; max-width:60ch; line-height:1.55; }
[class*="st-key-rlcard"] { background:var(--surface); border:1px solid var(--line); border-radius:16px; padding:24px 24px 18px; }
[class*="st-key-rlresult"] { background:var(--surface); border:1px solid var(--line); border-radius:16px; padding:26px; box-shadow:var(--shadow); }
[class*="st-key-rlcard"] label p, [class*="st-key-rlcard"] label { font-size:15px !important; font-weight:600 !important; color:var(--ink) !important; }
.stButton button[kind="primaryFormSubmit"], [data-testid="stFormSubmitButton"] button { border-radius:999px; height:48px; font-weight:600; font-size:16px; }

/* result */
.rl-meter { display:grid; grid-template-columns:repeat(3,1fr); gap:4px; margin:20px 0 6px; position:relative; }
.rl-meter span { height:10px; border-radius:6px; }
.rl-meter .m1 { background:#cfe9d8; } .rl-meter .m2 { background:#f6e3a8; } .rl-meter .m3 { background:#f5c6c2; }
.rl-meter .mk { position:absolute; top:-6px; width:4px; height:22px; border-radius:3px; background:var(--ink); transform:translateX(-2px); }
.rl-meter-l { display:grid; grid-template-columns:repeat(3,1fr); font-size:12px; color:var(--ink-3); }
.rl-meter-l div:nth-child(2) { text-align:center; } .rl-meter-l div:nth-child(3) { text-align:right; }
.rl-reason { font-size:16px; color:var(--ink); line-height:1.55; margin-top:16px; padding:14px 16px; background:#faf9f6; border-radius:12px; border:1px solid var(--line); }
.rl-list h4 { font-family:'Inter',sans-serif; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.06em; color:var(--ink-3); margin:22px 0 8px; }
.rl-li { display:flex; gap:10px; font-size:15px; color:var(--ink); line-height:1.45; padding:6px 0; }
.rl-li svg { flex:none; margin-top:2px; }
.rl-whatif { display:flex; justify-content:space-between; gap:12px; font-size:15px; padding:9px 0; border-top:1px solid var(--line); color:var(--ink); }
.rl-whatif b { font-weight:600; white-space:nowrap; }
.rl-note { font-size:13px; color:var(--ink-3); margin-top:14px; line-height:1.5; }
.rl-example { font-size:13px; color:var(--ink-3); margin-bottom:10px; }

/* how it works */
.rl-how { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:32px; }
.rl-how h3 { font-size:18px; margin-bottom:6px; }
.rl-how p { font-size:15px; color:var(--ink-2); line-height:1.55; margin:0; }
.rl-stats { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:0; border:1px solid var(--line); border-radius:16px; background:var(--surface); margin:32px 0 16px; }
.rl-stat { padding:18px 20px; border-left:1px solid var(--line); }
.rl-stat:first-child { border-left:none; }
.rl-stat .v { font-family:'Inter Tight',sans-serif; font-size:28px; font-weight:700; color:var(--ink); }
.rl-stat .l { font-size:13px; color:var(--ink-2); line-height:1.4; margin-top:2px; }
.rl-foot { margin-top:72px; padding-top:20px; border-top:1px solid var(--line); font-size:13px; color:var(--ink-3); line-height:1.6; }
.rl-foot a { color:var(--primary); }

@media (max-width: 1000px) { .rl-hero h1 { font-size:42px; } }
@media (max-width: 760px) {
  .rl-hero h1 { font-size:36px; }
  .rl-lead { font-size:17px; }
  .rl-steps, .rl-how { grid-template-columns:1fr; gap:22px; margin-top:48px; }
  .rl-section { margin-top:48px; }
  .rl-section h2 { font-size:27px; }
  .rl-stats { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .rl-stat:nth-child(3) { border-left:none; }
  .rl-stat:nth-child(n+3) { border-top:1px solid var(--line); }
  .rl-demo { height:396px; }
}
</style>
"""

CHECK_ICON = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
              'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 6 9 17l-5-5"/></svg>')
ICONS = {
    "low": CHECK_ICON,
    "medium": ('<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
               'stroke-linecap="round" aria-hidden="true"><path d="M12 7v6M12 17h.01"/><circle cx="12" cy="12" r="10"/></svg>'),
    "high": ('<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
             'stroke-linecap="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg>'),
}
UP = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#b42318" stroke-width="2" stroke-linecap="round" '
      'stroke-linejoin="round" aria-label="raises risk"><path d="M12 19V5M5 12l7-7 7 7"/></svg>')
DOWN = ('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#0a7d3b" stroke-width="2" stroke-linecap="round" '
        'stroke-linejoin="round" aria-label="lowers risk"><path d="M12 5v14M19 12l-7 7-7-7"/></svg>')
SHIELD = ('<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" '
          'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3 20 6v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/></svg>')



def show(markup: str) -> None:
    """Render trusted HTML (keeps inline SVG icons, which st.html strips).

    Lines are left-trimmed and blank lines removed so Markdown never turns
    indented HTML into a code block.
    """
    st.markdown("\n".join(ln.strip() for ln in markup.splitlines() if ln.strip()), unsafe_allow_html=True)




def inject() -> None:
    st.html(CSS)
