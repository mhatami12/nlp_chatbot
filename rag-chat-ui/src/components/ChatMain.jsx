import { useEffect, useRef, useState } from 'react';
import { Paperclip, Plus, X } from 'lucide-react';
import MessageText from './MessageText';

// 8 hex characters, the same form as the ids the server creates. crypto.getRandomValues also
// works on plain http, unlike crypto.randomUUID.
function newRequestId() {
  const bytes = crypto.getRandomValues(new Uint8Array(4));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

function ChatMain({ t, messages, setMessages, conversationId, onNewChat }) {
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('idle'); // idle | loading | result | error
  const [error, setError] = useState('');
  const [chips, setChips] = useState(t.chips);
  // PDFs attached to the next question (sent to /api/ask/attachment instead of /api/ask)
  const [attachments, setAttachments] = useState([]);
  const fileInputRef = useRef(null);
  const threadRef = useRef(null);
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
    const files = attachments;
    // the file names are shown under the question
    const userText = [question, ...files.map((f) => `\u{1F4CE} ${f.name}`)].join('\n');
    setMessages((prev) => [...prev, { role: 'user', text: userText }]);
    setQuery('');
    setAttachments([]);
    setError('');
    setStatus('loading');

    askAbortRef.current?.abort();
    const controller = new AbortController();
    askAbortRef.current = controller;
    // sent with the request; the server logs it under this id, and it is shown with any error,
    // even when no response arrives
    const requestId = newRequestId();

    try {
      let res;
      if (files.length > 0) {
        // multipart/form-data: the browser sets the Content-Type (with the boundary) itself
        const form = new FormData();
        form.append('query', question);
        files.forEach((f) => form.append('files', f));
        res = await fetch('/api/ask/attachment', {
          method: 'POST',
          headers: { 'X-Request-ID': requestId },
          credentials: 'include',
          body: form,
          signal: controller.signal,
        });
      } else {
        res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Request-ID': requestId },
          credentials: 'include',
          body: JSON.stringify({ query: question }),
          signal: controller.signal,
        });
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
      setMessages((prev) => [...prev, { role: 'assistant', text: data.answer, sources }]);
      setStatus('result');
    } catch (err) {
      if (err.name === 'AbortError') return; // cancelled by "New chat" or a newer question
      if (conversationIdRef.current !== conversationAtSubmit) return;
      setError(`${t.errorMessage} (Request ID: ${requestId})`);
      setStatus('error');
    }
  };

  // Files picked one after another add up (the same file twice counts once), at most
  // t.maxAttachments; the input is reset so the same file can be picked again after removing it.
  const handleFileChange = (e) => {
    const picked = Array.from(e.target.files || []);
    e.target.value = '';
    const isNew = (f) => !attachments.some((a) => a.name === f.name && a.size === f.size);
    const next = [...attachments, ...picked.filter(isNew)];
    if (next.length > t.maxAttachments) {
      setError(t.tooManyAttachments);
      setStatus('error');
    }
    setAttachments(next.slice(0, t.maxAttachments));
  };

  const removeAttachment = (index) => {
    setAttachments((prev) => prev.filter((_, i) => i !== index));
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
      {!isEmpty && (
        <button type="button" className="new-chat-btn" onClick={onNewChat}>
          <Plus size={16} aria-hidden="true" />
          <span>{t.newChat}</span>
        </button>
      )}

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
                <MessageText text={message.text} siteName={t.sourceSiteName} />
              ) : (
                <div className="message-text">{message.text}</div>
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
                      title={source.title}
                    >
                      <img src="/uni-trier-logo.jpg" alt="" className="source-chip-icon" />
                      <span>{message.sources.length > 1 ? `${t.sourceSiteName} ${i + 1}` : t.sourceSiteName}</span>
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
        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple
          onChange={handleFileChange}
          hidden
        />
        <button
          type="button"
          className="attach-btn"
          onClick={() => fileInputRef.current?.click()}
          aria-label={t.attachPdf}
          title={t.attachPdf}
          disabled={isLoading}
        >
          <Paperclip size={18} />
        </button>
        <input
          type="text"
          maxLength={5000}
          placeholder={t.inputPlaceholder}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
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

      {attachments.length > 0 && (
        <div className="attachment-pills">
          {attachments.map((file, i) => (
            <div key={`${file.name}-${file.size}`} className="attachment-pill">
              <Paperclip size={14} aria-hidden="true" />
              <span className="attachment-name" title={file.name}>{file.name}</span>
              <button
                type="button"
                onClick={() => removeAttachment(i)}
                aria-label={t.removeAttachment}
                disabled={isLoading}
              >
                <X size={14} />
              </button>
            </div>
          ))}
        </div>
      )}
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
