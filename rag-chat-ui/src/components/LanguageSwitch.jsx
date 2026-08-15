function LanguageSwitch({ lang, onChange }) {
  return (
    <div className="lang-switch">
      <button
        className={lang === 'de' ? 'active' : ''}
        onClick={() => onChange('de')}
      >
        DE
      </button>
      <button
        className={lang === 'en' ? 'active' : ''}
        onClick={() => onChange('en')}
      >
        EN
      </button>
    </div>
  );
}

export default LanguageSwitch;
