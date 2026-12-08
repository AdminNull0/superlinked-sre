import { useEffect, useRef, useState } from 'react';
import { Search } from 'lucide-react';

export interface CommandItem {
  id: string;
  label: string;
  hint: string;
  onSelect: () => void;
}

interface Props {
  open: boolean;
  onClose: () => void;
  items: CommandItem[];
}

export function CommandPalette({ open, onClose, items }: Props) {
  const [filter, setFilter] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const filtered = items.filter((item) =>
    `${item.label} ${item.hint}`.toLowerCase().includes(filter.trim().toLowerCase()),
  );

  useEffect(() => {
    if (open) {
      setFilter('');
      setActiveIndex(0);
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveIndex((prev) => (filtered.length ? (prev + 1) % filtered.length : 0));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveIndex((prev) =>
          filtered.length ? (prev - 1 + filtered.length) % filtered.length : 0,
        );
      } else if (e.key === 'Enter' && filtered[activeIndex]) {
        e.preventDefault();
        filtered[activeIndex].onSelect();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, filtered, activeIndex, onClose]);

  if (!open) return null;

  return (
    <div
      className="cmdk-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="cmdk-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="SuperSRE Command Palette"
      >
        <div className="cmdk-header">
          <Search size={16} aria-hidden="true" />
          <input
            ref={inputRef}
            className="cmdk-input"
            type="text"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value);
              setActiveIndex(0);
            }}
            placeholder="Jump to view, switch GitHub repo, or run AI triage..."
            aria-label="Filter commands"
          />
          <span className="kbd-chip">ESC</span>
        </div>
        <div className="cmdk-list" role="listbox">
          {filtered.length === 0 ? (
            <div style={{ padding: '12px', color: 'var(--text-muted)', fontSize: '0.84rem' }}>
              No matching commands.
            </div>
          ) : (
            filtered.map((item, idx) => (
              <button
                key={item.id}
                type="button"
                className="cmdk-item"
                data-active={idx === activeIndex ? 'true' : 'false'}
                onClick={() => {
                  item.onSelect();
                  onClose();
                }}
              >
                <span style={{ fontSize: '0.86rem', fontWeight: 500 }}>{item.label}</span>
                <span className="kbd-chip">{item.hint}</span>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
