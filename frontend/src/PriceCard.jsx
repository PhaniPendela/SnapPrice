// SnapPrice frontend — Phase 7 (US edition).
//
// PriceCard renders the price range band, mid-point estimate, the SHAP
// breakdown (green = adds value, red = lowers value) and a low-confidence
// warning. PriceEstimator (default export) holds the input form, POSTs to
// /estimate, and feeds the response into PriceCard.
//
// US deltas vs PLAN.md: zip_code instead of locality, bed/bath instead of
// BHK/furnishing, all money in USD. The response shape matches
// model/explain.py -> explain_prediction():
//   { price_low, price_mid, price_high,
//     shap_factors: [{ feature, label, impact_usd, direction }],
//     low_confidence, comp_count }

import React, { useState } from "react";

// --- Money formatting --------------------------------------------------------

const usd0 = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 0,
});

// "$320,000"
function formatUSD(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return usd0.format(n);
}

// "+$12,000" / "−$8,000"  (uses a real minus sign, not a hyphen)
function formatSignedUSD(n) {
  const sign = n >= 0 ? "+" : "−";
  return `${sign}${usd0.format(Math.abs(n))}`;
}

// --- The card (presentational) ----------------------------------------------

export function PriceCard({ result, query }) {
  if (!result) return null;

  const {
    price_low,
    price_mid,
    price_high,
    shap_factors = [],
    low_confidence,
    comp_count,
  } = result;

  return (
    <div style={styles.card}>
      {/* 1. Property details entered by the user */}
      {query && (
        <div style={styles.subject}>
          <span style={styles.subjectMain}>
            {fmtNum(query.bed)} bd · {fmtNum(query.bath)} ba ·{" "}
            {fmtNum(query.house_size)} sqft
          </span>
          <span style={styles.subjectSub}>
            {[query.city, query.state, query.zip_code]
              .filter(Boolean)
              .join(", ")}
          </span>
        </div>
      )}

      {/* 2 + 3. Mid-point estimate (large) and the low–high band */}
      <div style={styles.estimateBlock}>
        <div style={styles.estimateLabel}>Estimated value</div>
        <div style={styles.estimateMid}>{formatUSD(price_mid)}</div>
        <div style={styles.estimateBand}>
          {formatUSD(price_low)} <span style={styles.bandDash}>—</span>{" "}
          {formatUSD(price_high)}
        </div>
      </div>

      {/* 5. Low-confidence warning */}
      {low_confidence && (
        <div style={styles.warning}>
          ⚠️ Low confidence — only{" "}
          <strong>{comp_count}</strong> comparable{" "}
          {comp_count === 1 ? "listing" : "listings"} in this ZIP. The range is
          widened to reflect the uncertainty.
        </div>
      )}

      {/* 4. SHAP breakdown — green adds value, red lowers it */}
      <div style={styles.factors}>
        <div style={styles.factorsHeader}>What's driving this estimate</div>
        {shap_factors.length === 0 && (
          <div style={styles.factorEmpty}>No notable factors to report.</div>
        )}
        {shap_factors.map((f) => {
          const positive = f.direction
            ? f.direction === "positive"
            : f.impact_usd >= 0;
          return (
            <div key={f.feature} style={styles.factorRow}>
              <span
                style={{
                  ...styles.factorDot,
                  backgroundColor: positive ? COLORS.green : COLORS.red,
                }}
              />
              <span style={styles.factorLabel}>{f.label || f.feature}</span>
              <span
                style={{
                  ...styles.factorImpact,
                  color: positive ? COLORS.green : COLORS.red,
                }}
              >
                {formatSignedUSD(f.impact_usd)}
              </span>
            </div>
          );
        })}
      </div>

      {/* Comp footnote when not already shown in the warning */}
      {!low_confidence && comp_count != null && (
        <div style={styles.footnote}>
          Based on {comp_count} comparable{" "}
          {comp_count === 1 ? "listing" : "listings"} in this ZIP code.
        </div>
      )}
    </div>
  );
}

// --- The container: form + fetch (default export) ---------------------------

const EMPTY_FORM = {
  zip_code: "",
  city: "",
  state: "",
  bed: "3",
  bath: "2",
  house_size: "1500",
  acre_lot: "0.15",
  status: "for_sale",
};

// Where the FastAPI app lives. Override with VITE_API_BASE / REACT_APP_API_BASE,
// otherwise calls the same origin (works behind a dev proxy).
const API_BASE =
  (typeof import.meta !== "undefined" && import.meta.env?.VITE_API_BASE) ||
  (typeof process !== "undefined" && process.env?.REACT_APP_API_BASE) ||
  "";

export default function PriceEstimator() {
  const [form, setForm] = useState(EMPTY_FORM);
  const [result, setResult] = useState(null);
  const [query, setQuery] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  function update(field) {
    return (e) => setForm((f) => ({ ...f, [field]: e.target.value }));
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError(null);

    // Coerce the numeric fields; keep zip_code a string (e.g. "00601").
    const payload = {
      zip_code: form.zip_code.trim(),
      city: form.city.trim(),
      state: form.state.trim(),
      bed: Number(form.bed),
      bath: Number(form.bath),
      house_size: Number(form.house_size),
      acre_lot: form.acre_lot === "" ? null : Number(form.acre_lot),
      status: form.status,
    };

    try {
      const res = await fetch(`${API_BASE}/estimate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const detail = await res.text();
        throw new Error(`Server returned ${res.status}: ${detail || res.statusText}`);
      }
      const data = await res.json();
      setResult(data);
      setQuery(payload);
    } catch (err) {
      setError(err.message || "Could not reach the estimate service.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={styles.page}>
      <div style={styles.wrap}>
        <h1 style={styles.title}>SnapPrice</h1>
        <p style={styles.tagline}>
          Instant US home value estimate, with the reasons behind the number.
        </p>

        <form onSubmit={handleSubmit} style={styles.form}>
          <div style={styles.fieldRow}>
            <Field label="ZIP code" wide>
              <input
                style={styles.input}
                value={form.zip_code}
                onChange={update("zip_code")}
                placeholder="78701"
                inputMode="numeric"
                required
              />
            </Field>
            <Field label="City">
              <input
                style={styles.input}
                value={form.city}
                onChange={update("city")}
                placeholder="Austin"
              />
            </Field>
            <Field label="State">
              <input
                style={styles.input}
                value={form.state}
                onChange={update("state")}
                placeholder="Texas"
              />
            </Field>
          </div>

          <div style={styles.fieldRow}>
            <Field label="Beds">
              <input
                style={styles.input}
                type="number"
                min="0"
                step="1"
                value={form.bed}
                onChange={update("bed")}
                required
              />
            </Field>
            <Field label="Baths">
              <input
                style={styles.input}
                type="number"
                min="0"
                step="0.5"
                value={form.bath}
                onChange={update("bath")}
                required
              />
            </Field>
            <Field label="Home size (sqft)">
              <input
                style={styles.input}
                type="number"
                min="0"
                step="1"
                value={form.house_size}
                onChange={update("house_size")}
                required
              />
            </Field>
            <Field label="Lot (acres)">
              <input
                style={styles.input}
                type="number"
                min="0"
                step="0.01"
                value={form.acre_lot}
                onChange={update("acre_lot")}
              />
            </Field>
          </div>

          <div style={styles.fieldRow}>
            <Field label="Status">
              <select
                style={styles.input}
                value={form.status}
                onChange={update("status")}
              >
                <option value="for_sale">For sale</option>
                <option value="sold">Sold</option>
              </select>
            </Field>
            <div style={styles.submitWrap}>
              <button type="submit" style={styles.button} disabled={loading}>
                {loading ? "Estimating…" : "Get estimate"}
              </button>
            </div>
          </div>
        </form>

        {error && <div style={styles.error}>{error}</div>}

        <PriceCard result={result} query={query} />
      </div>
    </div>
  );
}

// --- Small helpers -----------------------------------------------------------

function Field({ label, wide, children }) {
  return (
    <label style={{ ...styles.field, flex: wide ? "1 1 140px" : "1 1 110px" }}>
      <span style={styles.fieldLabel}>{label}</span>
      {children}
    </label>
  );
}

function fmtNum(n) {
  if (n === null || n === undefined || n === "") return "—";
  const num = Number(n);
  return Number.isInteger(num) ? String(num) : String(num);
}

// --- Styles ------------------------------------------------------------------

// Green/red are used only for the SHAP add/lower factors (a PLAN requirement).
// Everything else is neutral grayscale.
const COLORS = {
  green: "#1a8a4a",
  red: "#c0392b",
  ink: "#222",
  sub: "#666",
  line: "#ddd",
  bg: "#fafafa",
};

const styles = {
  page: {
    minHeight: "100vh",
    background: COLORS.bg,
    padding: "32px 16px",
    fontFamily:
      "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    color: COLORS.ink,
  },
  wrap: { maxWidth: 640, margin: "0 auto" },
  title: { fontSize: 26, fontWeight: 700, margin: "0 0 4px" },
  tagline: { margin: "0 0 24px", color: COLORS.sub, fontSize: 15 },

  form: {
    background: "#fff",
    border: `1px solid ${COLORS.line}`,
    borderRadius: 8,
    padding: 20,
    marginBottom: 20,
  },
  fieldRow: { display: "flex", flexWrap: "wrap", gap: 12, marginBottom: 12 },
  field: { display: "flex", flexDirection: "column", minWidth: 0 },
  fieldLabel: { fontSize: 12, fontWeight: 600, color: COLORS.sub, marginBottom: 6 },
  input: {
    border: `1px solid ${COLORS.line}`,
    borderRadius: 6,
    padding: "9px 11px",
    fontSize: 15,
    color: COLORS.ink,
    outline: "none",
    background: "#fff",
    width: "100%",
    boxSizing: "border-box",
  },
  submitWrap: { display: "flex", alignItems: "flex-end", flex: "1 1 160px" },
  button: {
    width: "100%",
    background: COLORS.ink,
    color: "#fff",
    border: "none",
    borderRadius: 6,
    padding: "11px 16px",
    fontSize: 15,
    fontWeight: 600,
    cursor: "pointer",
  },

  error: {
    border: `1px solid ${COLORS.line}`,
    color: COLORS.red,
    borderRadius: 6,
    padding: "12px 14px",
    marginBottom: 20,
    fontSize: 14,
  },

  card: {
    background: "#fff",
    border: `1px solid ${COLORS.line}`,
    borderRadius: 8,
    padding: 24,
  },
  subject: {
    display: "flex",
    flexDirection: "column",
    gap: 2,
    paddingBottom: 16,
    borderBottom: `1px solid ${COLORS.line}`,
    marginBottom: 16,
  },
  subjectMain: { fontSize: 15, fontWeight: 600 },
  subjectSub: { fontSize: 13, color: COLORS.sub },

  estimateBlock: { textAlign: "center", marginBottom: 8 },
  estimateLabel: {
    fontSize: 12,
    fontWeight: 600,
    color: COLORS.sub,
    textTransform: "uppercase",
    letterSpacing: 0.5,
  },
  estimateMid: { fontSize: 40, fontWeight: 800, lineHeight: 1.1, margin: "6px 0" },
  estimateBand: { fontSize: 15, color: COLORS.sub },
  bandDash: { margin: "0 4px" },

  warning: {
    border: `1px solid ${COLORS.line}`,
    color: COLORS.ink,
    borderRadius: 6,
    padding: "11px 14px",
    fontSize: 13,
    margin: "16px 0",
  },

  factors: { marginTop: 20 },
  factorsHeader: { fontSize: 13, fontWeight: 700, marginBottom: 12 },
  factorEmpty: { fontSize: 13, color: COLORS.sub },
  factorRow: { display: "flex", alignItems: "center", gap: 10, padding: "7px 0" },
  factorDot: { width: 9, height: 9, borderRadius: "50%", flexShrink: 0 },
  factorLabel: { fontSize: 14, flex: 1 },
  factorImpact: { fontSize: 14, fontWeight: 700, fontVariantNumeric: "tabular-nums" },

  footnote: {
    marginTop: 16,
    paddingTop: 14,
    borderTop: `1px solid ${COLORS.line}`,
    fontSize: 12,
    color: COLORS.sub,
  },
};
