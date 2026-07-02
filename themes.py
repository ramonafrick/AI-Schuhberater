"""RunningBot — Theme-Definitionen (Dark + Light)

Dark Mode ist der Standard. Light Mode (beamertauglich) wird über die CSS-Klasse
'light-mode' auf <html> aktiviert. Toggle via Button in der App, Zustand wird
in localStorage gespeichert und beim nächsten Laden restauriert.
"""
import gradio as gr

# ── Init-Script: Läuft beim Seitenstart, restauriert gespeicherten Modus ──────
TOGGLE_JS = """() => {
    if (localStorage.getItem('runningbot-theme') === 'light') {
        document.documentElement.classList.add('light-mode');
    }
}"""

# ── Click-Handler für den Toggle-Button (inline JS, kein Python-Roundtrip) ────
TOGGLE_CLICK_JS = """() => {
    const h = document.documentElement;
    h.classList.toggle('light-mode');
    localStorage.setItem(
        'runningbot-theme',
        h.classList.contains('light-mode') ? 'light' : 'dark'
    );
}"""

# ── Gradio Base Theme (identisch für Dark + Light — CSS übernimmt den Rest) ───
GRADIO_THEME = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="green",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
).set(
    body_background_fill="transparent",
    body_background_fill_dark="transparent",
    block_background_fill="#0f1a14",
    block_background_fill_dark="#0f1a14",
    block_border_color="rgba(0,255,136,0.12)",
    block_border_width="1px",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color="rgba(0,255,136,0.55)",
    input_background_fill="#0c1510",
    input_background_fill_dark="#0c1510",
    input_border_color="rgba(0,255,136,0.18)",
    button_primary_background_fill="linear-gradient(135deg, #00cc6a, #00ff88)",
    button_primary_background_fill_hover="linear-gradient(135deg, #00df75, #00ffaa)",
    button_primary_text_color="#04100a",
    button_secondary_background_fill="rgba(0,255,136,0.07)",
    button_secondary_text_color="#00ff88",
    button_secondary_border_color="rgba(0,255,136,0.25)",
    layout_gap="20px",
)

# ══════════════════════════════════════════════════════════════════════════════
# DARK CSS (Standard — Variablen definieren die komplette Palette)
# ══════════════════════════════════════════════════════════════════════════════
_DARK_CSS = """
:root {
    --cg:        #00ff88;
    --cg-dim:    #00cc6a;
    --cg-glow:   rgba(0, 255, 136, 0.35);
    --bg:        #080d0a;
    --surface:   #0f1a14;
    --card:      #121f18;
    --inp:       #0c1510;
    --border:    rgba(0, 255, 136, 0.12);
    --border-hi: rgba(0, 255, 136, 0.28);
    --txt:       #dff5ea;
    --txt-dim:   #5e8f72;
    --btn-txt:   #04100a;
    --r-lg: 10px;
    --r-md:  7px;
    --r-sm:  5px;
    --gap:   14px;
}
body {
    background: radial-gradient(ellipse at 15% 10%, #0c1f14 0%, #080d0a 65%) !important;
    min-height: 100vh;
}
.gradio-container {
    background: transparent !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
fieldset.block + fieldset.block,
fieldset.block + div.form,
fieldset.block + div.block,
div.form + fieldset.block,
div.form + div.form,
div.form + div.block,
div.block + fieldset.block,
div.block + div.block {
    margin-top: var(--gap) !important;
}
.block, .form, fieldset.block {
    background: linear-gradient(145deg, var(--surface), var(--card)) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-lg) !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.45),
                inset 0 1px 0 rgba(0,255,136,0.04) !important;
    padding: 16px !important;
}
div#rag-params {
    background: linear-gradient(145deg, var(--surface), var(--card)) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-lg) !important;
    padding: 16px !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.45),
                inset 0 1px 0 rgba(0,255,136,0.04) !important;
    --block-background-fill: transparent !important;
    --background-fill-primary: transparent !important;
}
div#rag-params div#rag-params,
div#rag-params .form,
div#rag-params div.form,
div#rag-params .block,
div#rag-params fieldset.block,
div#rag-params .styler {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 2px 0 !important;
    margin: 0 !important;
}
div#rag-params h2 {
    text-align: center !important;
    margin-bottom: 10px !important;
    padding-bottom: 6px !important;
    border-bottom: 1px solid var(--border) !important;
}
/* gr.Group = eine Karte — äusserstes Element bekommt Rahmen/Schatten,
   alle inneren Wrapper + Blöcke werden transparent */
.gr-group:not(.gr-group .gr-group) {
    background: linear-gradient(145deg, var(--surface), var(--card)) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-lg) !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.45),
                inset 0 1px 0 rgba(0,255,136,0.04) !important;
    padding: 16px !important;
}
.gr-group > .gr-group,
.gr-group .styler {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
.gr-group .block,
.gr-group .form,
.gr-group fieldset.block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 6px 0 !important;
}
div#rag-params .slider_input_container {
    padding: 2px 4px !important;
    gap: 10px !important;
    align-items: center !important;
}
div#rag-params .min_value,
div#rag-params .max_value {
    font-size: 0.78em !important;
    color: var(--txt-dim) !important;
    min-width: 22px !important;
    text-align: center !important;
    flex-shrink: 0 !important;
    opacity: 0.8 !important;
}
div#rag-params input[type="number"] {
    background: rgba(0, 255, 136, 0.07) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-sm) !important;
    color: var(--cg) !important;
    text-align: center !important;
}
div#rag-params .label-wrap,
div#rag-params label {
    color: rgba(0, 255, 136, 0.65) !important;
    font-size: 0.84em !important;
    font-weight: 500 !important;
    margin-bottom: 4px !important;
}
div#rag-params .head {
    padding: 6px 0 2px 0 !important;
}
#main-header, #main-header * { text-align: center !important; }
#main-header table           { margin: 8px auto !important; }
#main-header td, #main-header th { text-align: center !important; }
#opt-config { padding: 14px 20px !important; }
html:not(.light-mode) label,
html:not(.light-mode) .label-wrap {
    color: rgba(0, 255, 136, 0.55) !important;
    font-size: 0.82em !important;
    font-weight: 500 !important;
    letter-spacing: 0.2px !important;
    text-transform: none !important;
    background: transparent !important;
}
button.primary {
    background: linear-gradient(135deg, var(--cg-dim) 0%, var(--cg) 100%) !important;
    color: var(--btn-txt) !important;
    border: none !important;
    border-radius: var(--r-md) !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px !important;
    box-shadow: 0 0 16px var(--cg-glow), 0 3px 10px rgba(0,204,106,0.3) !important;
    transition: box-shadow 0.2s ease, transform 0.15s ease !important;
}
button.primary:hover {
    box-shadow: 0 0 26px rgba(0,255,136,0.55), 0 5px 16px rgba(0,204,106,0.4) !important;
    transform: translateY(-1px) !important;
}
html:not(.light-mode) button.secondary {
    background: rgba(0,255,136,0.07) !important;
    color: var(--cg) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: var(--r-md) !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
html:not(.light-mode) button.secondary:hover {
    background: rgba(0,255,136,0.14) !important;
    box-shadow: 0 0 10px rgba(0,255,136,0.2) !important;
}
button.stop {
    background: rgba(255,70,70,0.1) !important;
    color: #ff6b6b !important;
    border: 1px solid rgba(255,70,70,0.25) !important;
    border-radius: var(--r-md) !important;
}
h1, h2, h3, h4 {
    color: var(--cg) !important;
    text-shadow: 0 0 16px rgba(0,255,136,0.2);
}
p, span, li { color: var(--txt); }
strong, b   { color: var(--cg) !important; }
input[type="text"], textarea {
    background: var(--inp) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-md) !important;
    color: var(--txt) !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
input[type="text"]:focus, textarea:focus {
    border-color: var(--border-hi) !important;
    box-shadow: 0 0 0 3px rgba(0,255,136,0.08) !important;
    outline: none !important;
}
input::placeholder, textarea::placeholder { color: var(--txt-dim) !important; }
input[type="radio"] { accent-color: var(--cg) !important; }
.chatbot, [data-testid="chatbot"] {
    background: var(--inp) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-lg) !important;
}
details, .accordion, [class*="accordion"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r-md) !important;
}
summary { color: var(--cg) !important; font-weight: 600 !important; }
input[type="range"] { accent-color: var(--cg) !important; }
#status-bar {
    background: linear-gradient(90deg, rgba(0,255,136,0.07), rgba(0,255,136,0.03));
    border: 1px solid var(--border-hi);
    border-radius: var(--r-sm);
    color: var(--cg) !important;
    text-align: center;
    font-size: 0.88em;
    padding: 8px 16px;
}
table { border-collapse: collapse; width: 100%; }
html:not(.light-mode) th {
    background: rgba(0,255,136,0.1) !important;
    color: var(--cg) !important;
    border: 1px solid var(--border) !important;
    padding: 7px 14px !important;
}
td {
    border: 1px solid rgba(0,255,136,0.07) !important;
    padding: 6px 14px !important;
    color: var(--txt) !important;
}
hr { border-color: var(--border) !important; margin: 4px 0 !important; }
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: rgba(0,255,136,0.25); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0,255,136,0.45); }
#msg-input, #msg-input * { animation: none !important; border-color: var(--border) !important; }

/* Theme-Toggle-Button */
#theme-toggle-btn { flex-shrink: 0 !important; }
#theme-toggle-btn button {
    font-size: 1.05em !important;
    padding: 6px 14px !important;
    white-space: nowrap !important;
}
#header-row { align-items: flex-start !important; gap: 12px !important; }
"""

# ══════════════════════════════════════════════════════════════════════════════
# LIGHT CSS — Beamertauglich: Dunkel-auf-Hell, kein Neon, hoher Kontrast
# Palette: Dunkelgrün #0d6e40 auf Weiss/Hellgrau — WCAG AAA
# ══════════════════════════════════════════════════════════════════════════════
_LIGHT_CSS = """
html.light-mode {
    color-scheme: light !important;
    --cg:        #0d6e40;
    --cg-dim:    #0a5a34;
    --cg-glow:   rgba(13, 110, 64, 0.08);
    --bg:        #f5f9f6;
    --surface:   #ffffff;
    --card:      #eef5f1;
    --inp:       #ffffff;
    --border:    rgba(13, 110, 64, 0.20);
    --border-hi: rgba(13, 110, 64, 0.45);
    --txt:       #122119;
    --txt-dim:   #3d6b50;
    --btn-txt:   #ffffff;
    /* Gradio Theme-Variablen */
    --block-label-text-color:         rgba(13, 110, 64, 0.80) !important;
    --body-text-color:                #122119 !important;
    --body-text-color-subdued:        #3d6b50 !important;
}

/* Hintergrund */
html.light-mode body {
    background: linear-gradient(145deg, #eef5f1 0%, #f5f9f6 100%) !important;
}

/* Karten & Blöcke: leichter Schatten statt dunklem */
html.light-mode .block,
html.light-mode .form,
html.light-mode fieldset.block {
    box-shadow: 0 2px 10px rgba(13,110,64,0.08),
                inset 0 1px 0 rgba(255,255,255,0.9) !important;
}

html.light-mode div#rag-params {
    box-shadow: 0 2px 10px rgba(13,110,64,0.08),
                inset 0 1px 0 rgba(255,255,255,0.9) !important;
}

/* gr.Group: äusserstes ist die eine Karte — alles darin transparent + rahmenlos.
   Gradio rendert gr.Group als 2× .gr-group > .styler.
   :not(.gr-group .gr-group) trifft nur das äusserste. */
html.light-mode .gr-group:not(.gr-group .gr-group) {
    background: linear-gradient(145deg, #ffffff, #eef5f1) !important;
    border: 1px solid rgba(13, 110, 64, 0.20) !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 10px rgba(13,110,64,0.08),
                inset 0 1px 0 rgba(255,255,255,0.9) !important;
    padding: 16px !important;
}
/* Inneres .gr-group + .styler: reine Wrapper, kein eigenes Styling */
html.light-mode .gr-group > .gr-group,
html.light-mode .gr-group .styler {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    border-radius: 0 !important;
}
/* Inline-CSS --layout-gap:1px überschreiben */
html.light-mode .gr-group .styler {
    --layout-gap:     var(--gap) !important;
    --form-gap-width: var(--gap) !important;
}
/* Alle .block/.form innerhalb .gr-group: kein eigener Schatten/Rahmen.
   Spezifität (0,2,1) schlägt die allgemeine .block-Regel (0,1,1). */
html.light-mode .gr-group .block,
html.light-mode .gr-group .form,
html.light-mode .gr-group fieldset.block {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 6px 0 !important;
}

/* Überschriften: kein Glow, dunkelgrün */
html.light-mode h1,
html.light-mode h2,
html.light-mode h3,
html.light-mode h4 {
    text-shadow: none !important;
}

/* Primary Button: solid ohne Neon-Glow */
html.light-mode button.primary {
    box-shadow: 0 2px 8px rgba(13,110,64,0.25),
                0 1px 3px rgba(13,110,64,0.15) !important;
}
html.light-mode button.primary:hover {
    box-shadow: 0 4px 14px rgba(13,110,64,0.35),
                0 2px 6px rgba(13,110,64,0.20) !important;
    transform: translateY(-1px) !important;
}

/* Secondary Button: Outlined-Stil — klar sichtbar auf hellem Hintergrund */
html.light-mode button.secondary {
    background: #ffffff !important;
    color: #0d6e40 !important;
    border: 1.5px solid #0d6e40 !important;
    border-radius: var(--r-md) !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    transition: all 0.2s ease !important;
}
html.light-mode button.secondary:hover {
    background: rgba(13,110,64,0.08) !important;
    box-shadow: 0 2px 8px rgba(13,110,64,0.15) !important;
}

/* RAG-Params Inputs: neutraler auf Weiss */
html.light-mode div#rag-params input[type="number"] {
    background: rgba(13, 110, 64, 0.05) !important;
}
html.light-mode div#rag-params .label-wrap,
html.light-mode div#rag-params label {
    color: rgba(13, 110, 64, 0.70) !important;
}

/* Labels global */
html.light-mode label,
html.light-mode .label-wrap {
    color: rgba(13, 110, 64, 0.65) !important;
}

/* Status-Bar */
html.light-mode #status-bar {
    background: linear-gradient(90deg,
        rgba(13,110,64,0.08), rgba(13,110,64,0.03)) !important;
    border-color: rgba(13,110,64,0.25) !important;
}

/* Tabellen */
html.light-mode th {
    background: rgba(13,110,64,0.08) !important;
}
html.light-mode td {
    border-color: rgba(13,110,64,0.10) !important;
}

/* Accordion */
html.light-mode details,
html.light-mode .accordion,
html.light-mode [class*="accordion"] {
    box-shadow: 0 1px 4px rgba(13,110,64,0.08) !important;
}

/* Scrollbar */
html.light-mode ::-webkit-scrollbar-track { background: #f0f7f3 !important; }
html.light-mode ::-webkit-scrollbar-thumb {
    background: rgba(13,110,64,0.22) !important;
}
html.light-mode ::-webkit-scrollbar-thumb:hover {
    background: rgba(13,110,64,0.40) !important;
}

/* ── Gradio-interne CSS-Variablen überschreiben ──────────────────────────── */
/* Gradio injiziert diese via Theme — bei Klassen-Toggle müssen wir sie
   ebenfalls zurücksetzen, sonst behalten Chatbot & Upload ihre dunklen Werte */
html.light-mode,
html.light-mode .gradio-container {
    --block-background-fill:          #ffffff !important;
    --block-background-fill-dark:     #ffffff !important;
    --block-border-color:             rgba(13,110,64,0.20) !important;
    --input-background-fill:          #ffffff !important;
    --input-background-fill-dark:     #ffffff !important;
    --body-background-fill:           #f5f9f6 !important;
    --background-fill-primary:        #ffffff !important;
    --background-fill-secondary:      #ffffff !important;
    --color-background-primary:       #ffffff !important;
    --color-background-secondary:     #eef5f1 !important;
    --neutral-50:  #f5f9f6 !important;
    --neutral-100: #eef5f1 !important;
    --neutral-200: #d8ece1 !important;
    --neutral-800: #122119 !important;
    --neutral-900: #0a1810 !important;
    --neutral-950: #060f0a !important;
}

/* ── Chatbot-Komponente ──────────────────────────────────────────────────── */
html.light-mode [data-testid="chatbot"],
html.light-mode .bubble-wrap,
html.light-mode .message-wrap {
    background: #ffffff !important;
    color: #122119 !important;
}
/* User-Bubble */
html.light-mode .bubble-wrap .user {
    background: #e2e8f0 !important;
    color: #1a202c !important;
    border: none !important;
    box-shadow: none !important;
}
/* Bot-Bubble */
html.light-mode .bubble-wrap .bot {
    background: #f7fafc !important;
    color: #1a202c !important;
    border: none !important;
    box-shadow: none !important;
}
/* Text in Bubbles: lesbar */
html.light-mode .bubble-wrap .user *,
html.light-mode .bubble-wrap .bot * {
    color: #1a202c !important;
}
/* Hintergrund innerhalb der Bubble-Divs nicht weiss überschreiben */
html.light-mode .bubble-wrap .user .panel-full-width,
html.light-mode .bubble-wrap .user [data-testid="user"] {
    background: transparent !important;
}
html.light-mode .bubble-wrap .bot .panel-full-width,
html.light-mode .bubble-wrap .bot [data-testid="bot"] {
    background: transparent !important;
}

/* ── Image-Upload-Widget ──────────────────────────────────────────────────── */
html.light-mode [data-testid="image"],
html.light-mode .image-container,
html.light-mode .upload-container,
html.light-mode div[class*="upload"],
html.light-mode div[class*="image"],
html.light-mode .svelte-1ipelgc,
html.light-mode .lg.svelte-1b6s6xi {
    background: #f5f9f6 !important;
    color: #122119 !important;
}

/* Upload-Bereich Drag-Zone */
html.light-mode .center.boundedheight.flex,
html.light-mode div[data-testid="upload-button"],
html.light-mode label[data-testid="upload-button"] {
    background: #eef5f1 !important;
    color: #3d6b50 !important;
}
/* Separator-Linie zwischen Drop-Zone und Toolbar — sehr subtil halten */
html.light-mode .wrap.svelte-1b6s6xi {
    background: #f5f9f6 !important;
    border-color: rgba(13,110,64,0.08) !important;
}

/* Upload SVG-Icon: stroke-basiert → color statt fill */
html.light-mode .icon-wrap,
html.light-mode .icon-wrap svg {
    color: #0d6e40 !important;
    opacity: 0.70 !important;
}

/* ══════════════════════════════════════════════════════════════════════════
   HARDCODED FARB-OVERRIDES — keine var()-Abhängigkeit
   Grund: Gradio-Theme-Variablen konkurrieren mit unseren CSS-Variablen.
   Lösung: alle neongrünen Elemente direkt mit #0d6e40 / #122119 überschreiben.
   ══════════════════════════════════════════════════════════════════════════ */

/* Allgemeiner Text */
html.light-mode p,
html.light-mode li,
html.light-mode em,
html.light-mode span:not(button span) {
    color: #122119 !important;
}

/* Fett / Bold (dark CSS: color: var(--cg) → neongrün im Dark Mode) */
html.light-mode strong,
html.light-mode b {
    color: #0d6e40 !important;
}

/* Überschriften (dark CSS: color: var(--cg) + text-shadow) */
html.light-mode h1,
html.light-mode h2,
html.light-mode h3,
html.light-mode h4 {
    color: #0d6e40 !important;
    text-shadow: none !important;
}

/* Accordion / Summary (dark CSS: color: var(--cg)) */
html.light-mode summary {
    color: #0d6e40 !important;
}

/* ── Tab-Navigation ──────────────────────────────────────────────────────── */
html.light-mode .tab-nav button,
html.light-mode button[role="tab"],
html.light-mode .tabs > div > button,
html.light-mode [role="tablist"] button {
    color: #3d6b50 !important;
    background: transparent !important;
    border-color: transparent !important;
}
html.light-mode button[role="tab"][aria-selected="true"],
html.light-mode .tab-nav button.selected {
    color: #0d6e40 !important;
    border-bottom-color: #0d6e40 !important;
    font-weight: 600 !important;
}
html.light-mode button[role="tab"]:hover {
    color: #0d6e40 !important;
    background: rgba(13,110,64,0.05) !important;
}

/* ── Alle Labels + Block-Labels — body-Präfix für maximale Spezifität ───── */
/* body-Prefix gibt (0,1,3) vs. dark CSS (0,1,2) → wir gewinnen immer       */
/* Farbe auf label + alle child spans */
html.light-mode body label,
html.light-mode body .label-wrap,
html.light-mode body label span,
html.light-mode body .label-wrap span,
html.light-mode body label[data-testid="block-label"],
html.light-mode body label[data-testid="block-label"] span,
html.light-mode body label[data-testid="block-label"] svg,
html.light-mode body fieldset > span,
html.light-mode body fieldset legend {
    color: #0d6e40 !important;
    opacity: 1 !important;
}
/* font-size NUR auf den Label-Container — child spans erben (kein Compounding).
   Dark mode macht es gleich: label→0.82em, span→inherit. */
html.light-mode body label,
html.light-mode body .label-wrap,
html.light-mode body label[data-testid="block-label"],
html.light-mode body fieldset > span,
html.light-mode body fieldset legend {
    font-size: 0.82em !important;
}

/* ── Inline-Code (dark background aus Markdown) ──────────────────────────── */
html.light-mode code {
    background: rgba(13,110,64,0.08) !important;
    color: #0d6e40 !important;
    border-radius: 3px !important;
    padding: 1px 5px !important;
}
html.light-mode pre,
html.light-mode pre code {
    background: #eef5f1 !important;
    color: #122119 !important;
    border: 1px solid rgba(13,110,64,0.15) !important;
}

/* ── Tabellen: Standard tr/td (Fallback) ─────────────────────────────────── */
html.light-mode body tr,
html.light-mode body tbody tr,
html.light-mode body table tr {
    background: #ffffff !important;
    background-color: #ffffff !important;
    color: #122119 !important;
}
html.light-mode body tbody tr:nth-child(even) {
    background: #f5f9f6 !important;
    background-color: #f5f9f6 !important;
}
html.light-mode body td {
    background: inherit !important;
    background-color: inherit !important;
    color: #122119 !important;
    border-color: rgba(13,110,64,0.10) !important;
}

/* ── Gradio 6 Dataframe: Header ──────────────────────────────────────────── */
/* Struktur: table.header-table > thead > tr > th.header-cell > div.cell-wrap */
/* Volltonfarbe nur auf dem äussersten Header-Element — Kinder transparent   */
html.light-mode th,
html.light-mode .header-cell {
    background-color: #deeee6 !important;
    color: #0d6e40 !important;
    border: none !important;
    border-bottom: 1px solid rgba(13, 110, 64, 0.22) !important;
    border-right: 1px solid rgba(13, 110, 64, 0.12) !important;
    font-weight: 600 !important;
    padding: 7px 14px !important;
}
/* Alle Kinder transparent — verhindert Farbstufeneffekt */
html.light-mode .header-cell .cell-wrap,
html.light-mode .header-cell .header-content {
    background: transparent !important;
    background-color: transparent !important;
    color: #0d6e40 !important;
}
html.light-mode .header-cell span,
html.light-mode span.header.text.wrap {
    color: #0d6e40 !important;
    background: transparent !important;
}
/* Header-Tabelle: kein äusserer Rahmen */
html.light-mode .header-table,
html.light-mode table.header-table {
    background: transparent !important;
    border: none !important;
}
/* Menü-Button (⋮) */
html.light-mode .cell-menu-button {
    color: rgba(13,110,64,0.50) !important;
    background: transparent !important;
    border: none !important;
}

/* ── Gradio 6 Dataframe: virtualisierte Rows (kein <tr>/<td>!) ─────────────
   Struktur: .virtual-body > .virtual-row > .body-cell > .cell-wrap > span   */
html.light-mode .virtual-body,
html.light-mode .virtual-row,
html.light-mode .body-cell,
html.light-mode .cell-wrap {
    background: #ffffff !important;
    background-color: #ffffff !important;
    color: #122119 !important;
}
html.light-mode .virtual-row.row-odd,
html.light-mode .virtual-row.row-odd .body-cell,
html.light-mode .virtual-row.row-odd .cell-wrap {
    background: #f5f9f6 !important;
    background-color: #f5f9f6 !important;
}
html.light-mode .body-cell span,
html.light-mode .cell-wrap span,
html.light-mode span.text.wrap {
    color: #122119 !important;
    background: transparent !important;
}

/* ── Upload-Bereich: Drag-Text sichtbar machen ──────────────────────────── */
/* "Bild hier ablegen", "- oder -", "Hochladen" — Gradio setzt diese weiss   */
/* Alle Text-Nodes innerhalb der Image-Komponente auf dunkel setzen           */
/* Alle Kinder des Image-Widgets auf sichtbare Farbe setzen               */
/* Gradio setzt Upload-Texte intern auf weiss — hier komplett überschreiben */
html.light-mode [data-testid="image"],
html.light-mode [data-testid="image"] span,
html.light-mode [data-testid="image"] p,
html.light-mode [data-testid="image"] div,
html.light-mode [data-testid="image"] a,
html.light-mode [data-testid="image"] button:not(.primary):not(.secondary):not(.stop) {
    color: #3d6b50 !important;
}

/* ── Chatbot Aktions-Buttons (Copy, Top-Right Controls) ─────────────────────
   Inline-Style setzt color: var(--block-label-text-color) — Variable-Override
   reicht nicht, direkte !important-Regel auf dem Element nötig.              */
html.light-mode .icon-button {
    color: #3d6b50 !important;
    background: transparent !important;
}
html.light-mode .icon-button:hover {
    color: #0d6e40 !important;
    background: rgba(13,110,64,0.08) !important;
}
html.light-mode .icon-button svg {
    color: inherit !important;
    fill: currentColor !important;
}
html.light-mode [class*="message-buttons"] button,
html.light-mode .icon-button-wrapper button {
    color: #3d6b50 !important;
}
/* Chatbot Top-Right Controls (Share, Download, Clear) */
html.light-mode [data-testid="chatbot"] .buttons button,
html.light-mode [data-testid="chatbot"] .buttons button svg,
html.light-mode .chatbot .buttons button,
html.light-mode .chatbot .buttons button svg {
    color: #3d6b50 !important;
    fill: currentColor !important;
}
html.light-mode [data-testid="chatbot"] .buttons button:hover,
html.light-mode .chatbot .buttons button:hover {
    color: #0d6e40 !important;
    background: rgba(13,110,64,0.08) !important;
}

/* ── Radio-Buttons: vollständiger Reset (Gradio nutzt appearance:none) ─────── */
html.light-mode input[type="radio"] {
    -webkit-appearance: none !important;
    appearance: none !important;
    color-scheme: light !important;
    width: 1.1em !important;
    height: 1.1em !important;
    border-radius: 50% !important;
    border: 2px solid rgba(13, 110, 64, 0.55) !important;
    background: #ffffff !important;
    cursor: pointer !important;
    display: inline-block !important;
    vertical-align: middle !important;
    flex-shrink: 0 !important;
}
html.light-mode input[type="radio"]:checked {
    background: #0d6e40 !important;
    border-color: #0d6e40 !important;
    box-shadow: inset 0 0 0 3px #ffffff !important;
}
html.light-mode input[type="checkbox"] {
    color-scheme: light !important;
    accent-color: #0d6e40 !important;
    background-color: #ffffff !important;
    border-color: rgba(13, 110, 64, 0.50) !important;
}

/* ── Radio-Option-Wrapper: kein Rahmen, kein Schatten ────────────────────── */
/* Gradio setzt data-testid="Wert-radio-label" auf jede Option               */
html.light-mode label[data-testid$="-radio-label"],
html.light-mode .wrap > label:not([data-testid="block-label"]) {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
    color: #122119 !important;
    padding: 2px 4px !important;
}
html.light-mode label[data-testid$="-radio-label"]:hover,
html.light-mode .wrap > label:not([data-testid="block-label"]):hover {
    background: rgba(13,110,64,0.05) !important;
    box-shadow: none !important;
}
html.light-mode label[data-testid$="-radio-label"]:has(input:checked),
html.light-mode .wrap > label:not([data-testid="block-label"]):has(input:checked) {
    background: rgba(13,110,64,0.07) !important;
    box-shadow: none !important;
}
html.light-mode .wrap > label > span,
html.light-mode [data-testid="radio-group"] label span,
html.light-mode .radio-group label span,
html.light-mode .choice-item span,
html.light-mode .items span {
    color: #122119 !important;
}
"""

# ── Kombiniertes CSS (wird an demo.launch übergeben) ─────────────────────────
COMBINED_CSS = _DARK_CSS + "\n" + _LIGHT_CSS
