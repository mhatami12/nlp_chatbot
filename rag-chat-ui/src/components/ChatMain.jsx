import { useEffect, useRef, useState } from 'react';
import { ExternalLink } from 'lucide-react';
import MessageText from './MessageText';
import { getClientId } from '../clientId';

// 8 hex characters, the same form as the ids the server creates. crypto.getRandomValues also
// works on plain http, unlike crypto.randomUUID.
function newRequestId() {
  const bytes = crypto.getRandomValues(new Uint8Array(4));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

// chat continuation: the last 5 question/answer pairs go with every question
const HISTORY_MESSAGES = 10;
const HISTORY_TEXT_CHARS = 1500;

function ChatMain({ t, messages, setMessages, conversationId }) {
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('idle'); // idle | loading | result | error
  const [error, setError] = useState('');
  const [chips, setChips] = useState(t.chips);
  const threadRef = useRef(null);
  const inputRef = useRef(null);
  const bottomRef = useRef(null);
  // Whether the thread is scrolled at (or near) the bottom - auto-scroll
  // only follows new/growing content while this is true, so a user who has
  // scrolled up to reread earlier messages doesn't get yanked back down.
  const isPinnedToBottomRef = useRef(true);
  const isEmpty = messages.length === 0;
  // Always-fresh mirror of conversationId for use inside async callbacks -
  // see submitQuestion, which captures the conversation a question was asked in
  // and compares against this ref once the answer comes back.
  const conversationIdRef = useRef(conversationId);
  conversationIdRef.current = conversationId;
  const askAbortRef = useRef(null);

  // "New chat" invalidates whatever /api/ask request was still in flight for
  // the previous conversation - cancel it outright and drop back to idle so
  // the new conversation doesn't inherit a stuck spinner or an error banner
  // that belongs to a request it never made.
  useEffect(() => {
    askAbortRef.current?.abort();
    setStatus('idle');
    setError('');
    // A new conversation starts pinned, regardless of where the previous
    // thread happened to be scrolled.
    isPinnedToBottomRef.current = true;
  }, [conversationId]);

  // Suggested questions are grounded in the actual ingested content (see
  // GET /api/suggested-questions); show the hardcoded defaults immediately
  // so the chip row is never empty, then swap in the real ones once they
  // load. Fall back to the defaults again if the request fails.
  useEffect(() => {
    const controller = new AbortController();
    setChips(t.chips);

    fetch('/api/suggested-questions', { credentials: 'include', signal: controller.signal })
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
  }, []);

  // Within a few pixels of the bottom still counts as "at the bottom" -
  // exact equality is unreliable across browsers/zoom levels due to
  // subpixel layout rounding.
  const NEAR_BOTTOM_PX = 48;

  const handleThreadScroll = () => {
    const container = threadRef.current;
    if (!container) return;
    const distanceFromBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight;
    isPinnedToBottomRef.current = distanceFromBottom <= NEAR_BOTTOM_PX;
  };

  // Follows the thread down as it grows - keyed on the last message's own
  // text (not just the messages array or its length) so this re-fires as
  // that message's content is updated in place (e.g. streamed tokens, or
  // the loading placeholder resolving into the final answer), not only
  // when a whole new message is appended. Skipped entirely if the user has
  // scrolled up to reread earlier messages.
  const lastMessage = messages[messages.length - 1];
  useEffect(() => {
    if (!isPinnedToBottomRef.current) return;
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [lastMessage?.text, lastMessage?.role, status]);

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

    // Capture which conversation this question belongs to - if the user clicks
    // "New chat" before the answer comes back, conversationIdRef will have moved
    // on and we know to drop the response instead of showing it in the new one.
    const conversationAtSubmit = conversationIdRef.current;

    // Asking a question is a deliberate call-to-action - resume following
    // the bottom even if the user had scrolled up, so the loading state and
    // incoming answer are immediately visible.
    isPinnedToBottomRef.current = true;
    // the last 5 question/answer pairs of this chat, so the server understands a follow-up
    // such as "and for the winter semester?"; long answers are cut, only their topic matters
    const history = messages
      .filter((m) => (m.role === 'user' || m.role === 'assistant') && m.text)
      .slice(-HISTORY_MESSAGES)
      .map((m) => ({ role: m.role, text: m.text.slice(0, HISTORY_TEXT_CHARS) }));
    // the outcome of every earlier answer of this chat (with or without a result/link): after too
    // many without, the server refers to the NLP Study Advisor (src/services/contact_fallback.py)
    const answerOutcomes = messages
      .filter((m) => m.role === 'assistant' && m.outcome)
      .map((m) => m.outcome);
    setMessages((prev) => [...prev, { role: 'user', text: question }]);
    setQuery('');
    setError('');
    setStatus('loading');

    askAbortRef.current?.abort();
    const controller = new AbortController();
    askAbortRef.current = controller;
    // sent with the request; the server logs it under this id, and it is shown with any error,
    // even when no response arrives
    const requestId = newRequestId();

    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Request-ID': requestId, 'X-Client-ID': getClientId() },
        credentials: 'include',
        body: JSON.stringify({ query: question, history, answer_outcomes: answerOutcomes }),
        signal: controller.signal,
      });

      if (res.status === 429) {
        // the server's per-IP question limit (src/api/rate_limit.py): say so instead of the
        // generic message, which would make the user try again at once
        if (conversationIdRef.current !== conversationAtSubmit) return;
        setError(t.rateLimitMessage);
        setStatus('error');
        return;
      }

      if (!res.ok) {
        // the user always sees the same generic message; the exact reason stays in the
        // response body and in the server logs under the request id
        throw new Error(`Request failed with status ${res.status}`);
      }

      const data = await res.json();

      if (conversationIdRef.current !== conversationAtSubmit) {
        // "New chat" was clicked meanwhile: the answer belongs to the old
        // conversation, so it must not show up in the new one.
        return;
      }

      // every page the answer is drawn from; older backends only send `source`
      const sources = data.cited_sources?.length ? data.cited_sources : data.source ? [data.source] : [];
      setMessages((prev) => [...prev, { role: 'assistant', text: data.answer, sources, outcome: data.outcome }]);
      setStatus('result');
    } catch (err) {
      if (err.name === 'AbortError') return; // cancelled by "New chat" or a newer question
      if (conversationIdRef.current !== conversationAtSubmit) return;
      setError(`${t.errorMessage} (Request ID: ${requestId})`);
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

  // Enter sends the question; Shift+Enter inserts a line break (the textarea's own default,
  // so it works the same on Windows, macOS and Linux). e.key is 'Enter' for both the main
  // Enter/Return key and the numeric keypad's Enter on every layout. Ctrl+Enter (Windows/Linux)
  // and Cmd+Enter (macOS) also send. While an input method (IME, e.g. Chinese, Japanese or
  // Korean) is still composing a word, Enter only confirms that word and must not send:
  // isComposing covers modern browsers, keyCode 229 covers Safari, which reports the
  // confirming Enter after composition has already ended.
  const handleInputKeyDown = (e) => {
    if (e.key !== 'Enter' || e.shiftKey || e.altKey) return;
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    submitQuestion(query);
  };

  // The textarea grows with its text (up to the max-height in index.css, then it scrolls)
  // and shrinks back to one line once the question is sent and the box is cleared.
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${el.scrollHeight}px`;
  }, [query]);

  // the sentence above a row of source links (singular or plural)
  const verifyHint = (count) => (count > 1 ? t.verifyLinks : t.verifyLink);

  const isLoading = status === 'loading';

  // The textarea is disabled while an answer loads, and a disabled element loses the focus, so
  // after every answer the user had to click into the box again. Give it back once the answer is
  // there, unless the user has clicked something else in the meantime (then the focus stays there).
  useEffect(() => {
    if (!isLoading && (document.activeElement === document.body || document.activeElement === null)) {
      inputRef.current?.focus();
    }
  }, [isLoading]);

  return (
    <main className={`main${isEmpty ? '' : ' chat-active'}`}>
      {isEmpty && (
        <>
          <div className="headline">{t.headline}</div>
          <div className="subtitle">{t.subtitle}</div>
        </>
      )}

      {!isEmpty && (
        <div className="chat-thread" ref={threadRef} onScroll={handleThreadScroll}>
          {messages.map((message, index) => (
            <div key={index} className={`message message-${message.role}`}>
              {message.role === 'assistant' ? (
                <MessageText
                  text={message.text}
                  siteName={t.sourceSiteName}
                  openLinkLabel={t.openLink}
                  verifyHint={verifyHint}
                />
              ) : (
                <div className="message-text">{message.text}</div>
              )}
              {message.role === 'assistant' && message.sources?.length > 0 && (
                <div className="source-hint">{verifyHint(message.sources.length)}</div>
              )}
              {message.role === 'assistant' && message.sources?.length > 0 && (
                <div className="source-chips">
                  {message.sources.map((source, i) => (
                    <a
                      key={source.url}
                      className="source-chip"
                      href={source.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      title={`${source.title} (${t.openLink})`}
                    >
                      <img src="/uni-trier-logo.jpg" alt="" className="source-chip-icon" />
                      <span>{message.sources.length > 1 ? `${t.sourceSiteName} ${i + 1}` : t.sourceSiteName}</span>
                      <ExternalLink size={12} className="source-chip-arrow" aria-hidden="true" />
                    </a>
                  ))}
                </div>
              )}
            </div>
          ))}
          {isLoading && (
            <div className="message message-assistant message-loading">
              <div className="message-text">{t.thinking}</div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      )}

      <form className="search-bar" onSubmit={handleSubmit}>
        <textarea
          ref={inputRef}
          rows={1}
          maxLength={1500}
          placeholder={t.inputPlaceholder}
          aria-label={t.inputPlaceholder}
          title={t.newLineHint}
          enterKeyHint="send"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleInputKeyDown}
          disabled={isLoading}
        />
        <span className="rag-badge">RAG</span>
        <button className="send-btn" type="submit" aria-label={t.send} disabled={isLoading}>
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
