import { useEffect, useRef, useState } from 'react';
import { Menu } from 'lucide-react';
import LanguageSwitch from './LanguageSwitch.jsx';

function ChatMain({ t, lang, onLangChange, messages, setMessages, activeSessionId, onOpenSidebar }) {
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('idle'); // idle | loading | result | error
  const [error, setError] = useState('');
  const [chips, setChips] = useState(t.chips);
  const threadRef = useRef(null);
  const isEmpty = messages.length === 0;
  // Always-fresh mirror of activeSessionId for use inside async callbacks -
  // see submitQuestion, which captures the session a question was asked in
  // and compares against this ref once the answer comes back.
  const activeSessionIdRef = useRef(activeSessionId);
  activeSessionIdRef.current = activeSessionId;
  const askAbortRef = useRef(null);

  // Switching sessions invalidates whatever /api/ask request was still in
  // flight for the previous one - cancel it outright and drop back to idle
  // so the new session's view doesn't inherit a stuck spinner or an error
  // banner that belongs to a request it never made.
  useEffect(() => {
    askAbortRef.current?.abort();
    setStatus('idle');
    setError('');
  }, [activeSessionId]);

  // Suggested questions are grounded in the actual ingested content (see
  // GET /api/suggested-questions); show the hardcoded defaults immediately
  // so the chip row is never empty, then swap in the real ones once they
  // load. Fall back to the defaults again if the request fails.
  useEffect(() => {
    const controller = new AbortController();
    setChips(t.chips);

    fetch(`/api/suggested-questions?lang=${lang}`, { credentials: 'include', signal: controller.signal })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`status ${res.status}`))))
      .then((data) => {
        if (Array.isArray(data.questions) && data.questions.length > 0) {
          setChips(data.questions);
        }
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setChips(t.chips);
      });

    return () => {
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lang]);

  useEffect(() => {
    const container = threadRef.current;
    if (container) {
      container.scrollTop = container.scrollHeight;
    }
  }, [messages, status]);

  useEffect(() => {
    if (isEmpty) {
      setQuery('');
      setStatus('idle');
      setError('');
    }
  }, [isEmpty]);

  const submitQuestion = async (rawQuestion) => {
    const question = rawQuestion.trim();
    if (!question || status === 'loading') return;

    // Capture which session this question belongs to - if the user switches
    // sessions before the answer comes back, activeSessionIdRef will have
    // moved on and we know to drop the response instead of appending it to
    // whatever session happens to be showing by then.
    const sessionAtSubmit = activeSessionIdRef.current;

    setMessages((prev) => [...prev, { role: 'user', text: question }]);
    setQuery('');
    setError('');
    setStatus('loading');

    askAbortRef.current?.abort();
    const controller = new AbortController();
    askAbortRef.current = controller;

    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ query: question, lang }),
        signal: controller.signal,
      });

      if (!res.ok) {
        throw new Error(`Request failed with status ${res.status}`);
      }

      const data = await res.json();

      if (activeSessionIdRef.current !== sessionAtSubmit) {
        // Superseded by a session switch. The answer was already persisted
        // server-side under the original session (see chat.py's api_ask),
        // so it'll show up naturally if the user switches back - nothing
        // to do here but avoid leaking it into the session now showing.
        return;
      }

      setMessages((prev) => [...prev, { role: 'assistant', text: data.answer, source: data.source || null }]);
      setStatus('result');
    } catch (err) {
      if (err.name === 'AbortError') return; // cancelled by a session switch or a newer question
      if (activeSessionIdRef.current !== sessionAtSubmit) return;
      setError(t.errorMessage);
      setStatus('error');
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    submitQuestion(query);
  };

  const handleChipClick = (chipText) => {
    submitQuestion(chipText);
  };

  const isLoading = status === 'loading';

  return (
    <main className={`main${isEmpty ? '' : ' chat-active'}`}>
      <button className="hamburger-btn" onClick={onOpenSidebar} aria-label={t.openMenu}>
        <Menu size={20} />
      </button>
      <LanguageSwitch lang={lang} onChange={onLangChange} />

      {isEmpty && (
        <>
          <div className="headline">{t.headline}</div>
          <div className="subtitle">{t.subtitle}</div>
        </>
      )}

      {!isEmpty && (
        <div className="chat-thread" ref={threadRef}>
          {messages.map((message, index) => (
            <div key={index} className={`message message-${message.role}`}>
              <div className="message-text">{message.text}</div>
              {message.role === 'assistant' && message.source && (
                <a
                  className="source-chip"
                  href={message.source.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={message.source.title}
                >
                  <img src="/uni-trier-logo.jpg" alt="" className="source-chip-icon" />
                  <span>{t.sourceSiteName}</span>
                </a>
              )}
            </div>
          ))}
          {isLoading && (
            <div className="message message-assistant message-loading">
              <div className="message-text">{t.thinking}</div>
            </div>
          )}
        </div>
      )}

      <form className="search-bar" onSubmit={handleSubmit}>
        <span className="search-plus-icon" style={{ color: 'var(--muted)', fontSize: '18px' }}>+</span>
        <input
          type="text"
          placeholder={t.inputPlaceholder}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          disabled={isLoading}
        />
        <span className="rag-badge">RAG</span>
        <button className="send-btn" type="submit" aria-label="Senden" disabled={isLoading}>
          {isLoading ? (
            <span className="send-spinner" aria-hidden="true" />
          ) : (
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="white"
              strokeWidth="2"
            >
              <path d="M12 19V5M5 12l7-7 7 7" />
            </svg>
          )}
        </button>
      </form>

      {status === 'error' && <div className="inline-error">{error}</div>}

      {isEmpty && (
        <div className="chips">
          {chips.map((chip) => (
            <div
              key={chip.text}
              className="chip"
              role="button"
              tabIndex={0}
              onClick={() => handleChipClick(chip.text)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  handleChipClick(chip.text);
                }
              }}
            >
              <span>{chip.emoji} {chip.text}</span>
            </div>
          ))}
        </div>
      )}
    </main>
  );
}

export default ChatMain;
