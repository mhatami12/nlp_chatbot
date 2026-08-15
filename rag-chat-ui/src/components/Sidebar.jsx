import { useState } from 'react';
import { Trash2, X } from 'lucide-react';

function Sidebar({ t, onNewChat, sessions, activeSessionId, onSelectSession, onDeleteSession, open, onClose }) {
  const [confirmingId, setConfirmingId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);
  const [errorId, setErrorId] = useState(null);

  const handleDeleteClick = (e, sessionId) => {
    e.stopPropagation();
    setErrorId(null);
    setConfirmingId(sessionId);
  };

  const handleCancel = (e) => {
    e.stopPropagation();
    setConfirmingId(null);
  };

  const handleConfirm = async (e, sessionId) => {
    e.stopPropagation();
    setDeletingId(sessionId);
    try {
      await onDeleteSession(sessionId);
      setConfirmingId(null);
    } catch {
      setErrorId(sessionId);
      setConfirmingId(null);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <aside className={`sidebar${open ? ' open' : ''}`}>
      <button className="sidebar-close-btn" onClick={onClose} aria-label={t.closeMenu}>
        <X size={18} />
      </button>
      <button
        className="new-chat"
        onClick={() => {
          onNewChat();
          onClose?.();
        }}
      >
        <span style={{ fontSize: '16px', lineHeight: 1 }}>+</span>
        <span>{t.newChat}</span>
      </button>

      <div className="section-label">{t.history}</div>
      <div className="history">
        {sessions.map((session) => {
          const isConfirming = confirmingId === session.session_id;
          const isDeleting = deletingId === session.session_id;
          const hasError = errorId === session.session_id;

          return (
            <div key={session.session_id} className="history-entry">
              {isConfirming ? (
                <div className="history-item history-confirm">
                  <span className="confirm-text">{t.deleteConfirm}</span>
                  <div className="confirm-actions">
                    <button
                      type="button"
                      className="confirm-btn confirm-btn-danger"
                      onClick={(e) => handleConfirm(e, session.session_id)}
                      disabled={isDeleting}
                    >
                      {t.confirm}
                    </button>
                    <button
                      type="button"
                      className="confirm-btn"
                      onClick={handleCancel}
                      disabled={isDeleting}
                    >
                      {t.cancel}
                    </button>
                  </div>
                </div>
              ) : (
                <div
                  className={`history-item${session.session_id === activeSessionId ? ' active' : ''}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => {
                    onSelectSession(session.session_id);
                    onClose?.();
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onSelectSession(session.session_id);
                      onClose?.();
                    }
                  }}
                >
                  <span className="history-item-text">{session.preview || t.newChat}</span>
                  <button
                    type="button"
                    className="history-delete-btn"
                    aria-label={t.deleteChat}
                    title={t.deleteChat}
                    onClick={(e) => handleDeleteClick(e, session.session_id)}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              )}
              {hasError && <div className="history-item-error">{t.deleteError}</div>}
            </div>
          );
        })}
      </div>
    </aside>
  );
}

export default Sidebar;
