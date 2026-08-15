import { useEffect, useRef, useState } from 'react';
import Sidebar from './components/Sidebar.jsx';
import ChatMain from './components/ChatMain.jsx';
import { strings } from './i18n/strings.js';

// Messages saved before source persistence existed (or user messages, which
// never have a source) come back with source_label/source_url as null - the
// resulting `source: null` is exactly what ChatMain already checks for to
// skip rendering the chip, so no extra guarding is needed here.
const toClientMessage = (m) => ({
  role: m.role,
  text: m.content,
  source: m.source_url ? { url: m.source_url, title: m.source_label } : null,
});

function App() {
  const [lang, setLang] = useState('de');
  const t = strings[lang];
  const [messagesByLang, setMessagesByLang] = useState({ de: [], en: [] });
  const messages = messagesByLang[lang];
  const loadedLangsRef = useRef({});
  const sessionsLoadedRef = useRef(false);
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  // Mirrors activeSessionId but always reads current inside async callbacks
  // (state read in a closure would be stale to whatever it was when that
  // closure was created) - this is what lets a late-resolving fetch tell
  // whether the user has since navigated away from the session it was for.
  const activeSessionIdRef = useRef(activeSessionId);
  activeSessionIdRef.current = activeSessionId;
  const selectSessionAbortRef = useRef(null);
  // Guards against overlapping POST /api/sessions/new calls - e.g. a double
  // click or a mashed button - which would otherwise each mint their own
  // session and race to become the active one.
  const newSessionInFlightRef = useRef(false);

  const setMessages = (updater) => {
    setMessagesByLang((prev) => ({
      ...prev,
      [lang]: typeof updater === 'function' ? updater(prev[lang]) : updater,
    }));
  };

  const refreshSessions = () => {
    fetch('/api/sessions', { credentials: 'include' })
      .then((res) => (res.ok ? res.json() : { sessions: [] }))
      .then((data) => setSessions(data.sessions))
      .catch(() => {});
  };

  const handleNewChat = async () => {
    if (newSessionInFlightRef.current) return;
    newSessionInFlightRef.current = true;
    selectSessionAbortRef.current?.abort();
    try {
      const res = await fetch('/api/sessions/new', { method: 'POST', credentials: 'include' });
      if (res.ok) {
        const data = await res.json();
        activeSessionIdRef.current = data.session_id;
        setActiveSessionId(data.session_id);
      }
    } catch {
      // Keep the previous session active if the request fails.
    } finally {
      newSessionInFlightRef.current = false;
    }
    setMessagesByLang({ de: [], en: [] });
    refreshSessions();
  };

  const handleDeleteSession = async (sessionId) => {
    const res = await fetch(`/api/sessions/${sessionId}`, {
      method: 'DELETE',
      credentials: 'include',
    });
    if (!res.ok) {
      throw new Error(`Request failed with status ${res.status}`);
    }
    const data = await res.json();

    setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));

    if (!data.was_active) return;

    // The deleted session was the one on screen: cancel any in-flight
    // fetch for it and clear the view immediately so the deleted
    // session's messages can't flash back in, then mint a replacement
    // session right away (same as clicking "New Chat") so the user lands
    // on a clean, ready-to-use chat instead of a dead "no session" state.
    selectSessionAbortRef.current?.abort();
    activeSessionIdRef.current = null;
    setMessagesByLang({ de: [], en: [] });
    setActiveSessionId(null);

    if (newSessionInFlightRef.current) return;
    newSessionInFlightRef.current = true;
    try {
      const newRes = await fetch('/api/sessions/new', { method: 'POST', credentials: 'include' });
      if (newRes.ok) {
        const newData = await newRes.json();
        activeSessionIdRef.current = newData.session_id;
        setActiveSessionId(newData.session_id);
      }
    } catch {
      // Keep the cleared/no-session state if minting a replacement fails.
    } finally {
      newSessionInFlightRef.current = false;
    }
    refreshSessions();
  };

  const handleSelectSession = async (sessionId) => {
    // Cancel whatever session-history fetch was still in flight - either it
    // was for this same session (no need for two) or for a session the user
    // has now clicked away from again.
    selectSessionAbortRef.current?.abort();
    const controller = new AbortController();
    selectSessionAbortRef.current = controller;

    // Mark the switch immediately (before the network round trip) so any
    // older in-flight request - this one or a still-pending /api/ask - can
    // tell it's no longer for the active session as soon as the click
    // happens, not just once this fetch resolves.
    activeSessionIdRef.current = sessionId;
    setActiveSessionId(sessionId);

    try {
      const res = await fetch(`/api/sessions/${sessionId}/messages?lang=${lang}`, {
        credentials: 'include',
        signal: controller.signal,
      });
      if (!res.ok) return;
      const data = await res.json();
      if (activeSessionIdRef.current !== sessionId) return; // superseded by a newer switch
      setMessagesByLang((prev) => ({
        ...prev,
        [lang]: data.messages.map(toClientMessage),
      }));
    } catch (err) {
      if (err.name === 'AbortError') return;
      // Ignore; sidebar selection simply won't change.
    }
  };

  // Restore each language's thread from the server once per page load - on
  // mount for whichever language is active, and again the first time the
  // user switches to the other one. Only fetching once per language (instead
  // of on every switch) means "New Chat" clearing the visible thread doesn't
  // get silently undone by toggling languages back and forth.
  useEffect(() => {
    if (loadedLangsRef.current[lang]) return;
    loadedLangsRef.current[lang] = true;

    const controller = new AbortController();

    fetch(`/api/history?lang=${lang}`, { credentials: 'include', signal: controller.signal })
      .then((res) => (res.ok ? res.json() : { session_id: null, messages: [] }))
      .then((data) => {
        setMessagesByLang((prev) => ({
          ...prev,
          [lang]: data.messages.map(toClientMessage),
        }));
        if (data.session_id) {
          activeSessionIdRef.current = data.session_id;
          setActiveSessionId(data.session_id);
        }
        // Only fetch the sessions list once the session_id/device_id cookies
        // are guaranteed to exist (i.e. after this call resolves), and only
        // once overall - otherwise a parallel fetch on first-ever visit could
        // race the cookie creation and mint a second, orphaned device_id.
        if (!sessionsLoadedRef.current) {
          sessionsLoadedRef.current = true;
          refreshSessions();
        }
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
      });

    return () => {
      controller.abort();
    };
  }, [lang]);

  // Lets the mobile drawer be dismissed with Escape in addition to the
  // backdrop tap and the in-drawer close button.
  useEffect(() => {
    if (!sidebarOpen) return;
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') setSidebarOpen(false);
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [sidebarOpen]);

  return (
    <>
      <Sidebar
        t={t}
        onNewChat={handleNewChat}
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />
      {sidebarOpen && (
        <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />
      )}
      <ChatMain
        t={t}
        lang={lang}
        onLangChange={setLang}
        messages={messages}
        setMessages={setMessages}
        activeSessionId={activeSessionId}
        onOpenSidebar={() => setSidebarOpen(true)}
      />
    </>
  );
}

export default App;
