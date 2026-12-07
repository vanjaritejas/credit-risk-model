# RiskLens design system

**Direction: calm, plain-spoken, trustworthy.** A consumer fintech look: a
warm off-white page, dark ink text, **one** green action colour, big
left-aligned headlines, and real product visuals (the result card itself)
instead of decoration. References studied: Wise (one strong colour, bold
plain headline, pill buttons), Mercury (calm surfaces, one accent, product
first) and Experian's credit-score page (one clear call to action,
plain-language promises). We learn the patterns and copy none of their branding.

Avoid: purple/blue gradients, glass effects, emoji as icons, gradient text,
three identical feature cards, everything centred.

## Colour (each colour has one job)

| Token | Value | Role |
|---|---|---|
| `--ink` | `#0e1a2b` | Headings and body text (15.9:1 on page) |
| `--ink-2` | `#4a5565` | Secondary text, labels (7.2:1) |
| `--ink-3` | `#7b8494` | Hints, captions (4.6:1) |
| `--page` | `#f7f6f2` | Page background (warm off-white) |
| `--surface` | `#ffffff` | Cards, form, result |
| `--line` | `#e5e2da` | Borders, dividers |
| `--primary` | `#0b6e4f` | Buttons, links, selected options, focus ring (5.9:1 on white) |
| `--primary-ink` | `#ffffff` | Text on primary |
| `--primary-soft` | `#e6f2ed` | Selected-option background, hover |
| `--low` | `#0a7d3b` on `#e7f6ec` | "Low risk" result (always with ✓ icon + word) |
| `--medium` | `#8a5a00` on `#fff4d6` | "Medium risk" result (with ! icon + word) |
| `--high` | `#b42318` on `#fdeceb` | "High risk" result (with ✕ icon + word) |

Risk colours are only for the result. They never carry meaning alone: there is always an icon and a word.

## Typography

* **Inter Tight** (600/700) for headings; **Inter** (400/500/600) for everything else.
* Scale (px / line height): 52/1.05 hero (36 on mobile) · 32/1.15 h2 · 22/1.3 h3 · 18/1.55 lead · 16/1.6 body · 14/1.5 small · 12/1.4 caption (uppercase, +0.06em).
* Body never below 16px; text blocks max 64ch.

## Spacing and layout

* 4-based scale: 4, 8, 12, 16, 24, 32, 48, 72, 96.
* Content width 1120px; section spacing 72px (48px on mobile).
* Hero: text left, animated product preview right (stacks on mobile).

## Shape and depth

* Radius: 10px inputs and small tiles, 16px cards, 999px buttons and chips.
* One shadow: `0 1px 2px rgba(14,26,43,.06), 0 8px 24px rgba(14,26,43,.06)` on the result card and hero preview only.

## Components

* **Primary button:** green pill, white text, 48px tall; hover darkens to `#095c42`; 3px focus ring `#0b6e4f55`; disabled 40% opacity.
* **Secondary button:** white pill, 1px `--line` border, ink text.
* **Quiet link:** primary green, underline on hover.
* **Choice chips** (the main input): large tappable options with a short label + hint; the selected one gets a `--primary-soft` fill and a green border.
* **Inputs:** 48px, 10px radius, `--line` border, green focus ring, helper text under the field.
* **Result card:** big risk word + icon, one-sentence reason, a 3-segment meter, and "what helps / what hurts" lists.
* **Steps:** numbered 1-2-3 row (number in a green-outlined circle), not identical cards.
* **Footer:** one line, small, `--ink-3`: data source, licence, "demo, not financial advice".

## Imagery, icons, motion

* Icons: simple 1.75px-stroke line icons (inline SVG), never emoji.
* Imagery: the product itself (an animated result-card preview), no stock photos.
* Motion: one hero loop (about 9 s) showing answer → meter fills → result appears; 200 ms ease-out for hover and selection. Respect `prefers-reduced-motion` (show the final frame, no loop).
