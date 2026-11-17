import { ShieldAlert } from 'lucide-react';

// Permanent reminder on the left side of the chat UI that the chatbot's answers must be
// checked against the official pages before anyone relies on them. It has no close
// button on purpose: it stays visible for every chat. On narrow screens it becomes a
// strip above the chat (see .validation-panel in index.css). Texts: validationTitle and
// validationText in src/i18n/strings.js.
function ValidationNotice({ t }) {
  return (
    <aside className="validation-panel">
      <div className="validation-notice" role="note" aria-label={t.validationTitle}>
        <div className="validation-notice-title">
          <ShieldAlert size={15} aria-hidden="true" />
          <span>{t.validationTitle}</span>
        </div>
        <p className="validation-notice-text">{t.validationText}</p>
      </div>
    </aside>
  );
}

export default ValidationNotice;
