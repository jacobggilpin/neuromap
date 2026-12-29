import React from 'react';
import { Activity, BarChart3, Cpu, Moon, Sun, Upload } from 'lucide-react';

export type WorkspaceTab = 'workstation' | 'bridge' | 'benchmarks';

interface TopBarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  isDark: boolean;
  onToggleTheme: () => void;
  onTriggerFileOpen: () => void;
  wsConnected: boolean;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onTabChange,
  isDark,
  onToggleTheme,
  onTriggerFileOpen,
  wsConnected,
}) => {
  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-[#DADCE0] bg-white px-4 dark:border-[#3C4043] dark:bg-[#1E1F20]">
      {/* Zone 1: Brand Wordmark */}
      <div className="flex min-w-0 items-center gap-2.5">
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#1A73E8] text-white dark:bg-[#8AB4F8] dark:text-[#131314]">
          <Activity className="h-4 w-4" strokeWidth={2.4} />
        </div>
        <div className="flex items-baseline gap-2 truncate">
          <span className="font-['Plus_Jakarta_Sans'] text-base font-bold tracking-tight text-[#1F1F1F] dark:text-[#E3E3E3]">
            Neuromap
          </span>
          <span className="hidden text-xs text-[#5F6368] md:inline dark:text-[#9AA0A6]">
            EEG &amp; UniversalBrain Studio
          </span>
        </div>
      </div>

      {/* Zone 2: Primary Navigation Links */}
      <nav className="flex items-center gap-1" aria-label="Primary Workspace Navigation">
        {(
          [
            { id: 'workstation', label: 'Workstation', icon: Activity },
            { id: 'bridge', label: 'Local Bridge & Ollama', icon: Cpu },
            { id: 'benchmarks', label: 'Benchmarks & Research', icon: BarChart3 },
          ] as const
        ).map((item) => {
          const Icon = item.icon;
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onTabChange(item.id)}
              className={`relative inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
                active
                  ? 'bg-[#E8F0FE] text-[#1A73E8] dark:bg-[#282A2C] dark:text-[#8AB4F8]'
                  : 'text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C]/60 dark:hover:text-[#E3E3E3]'
              }`}
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{item.label}</span>
              {item.id === 'bridge' && wsConnected && (
                <span className="ml-0.5 text-[10px] font-semibold text-[#188038] dark:text-[#81C995]">
                  · Live
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Zone 3: File Import CTA + Theme Toggle */}
      <div className="flex shrink-0 items-center gap-2">
        <button
          type="button"
          onClick={onTriggerFileOpen}
          className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#1A73E8] px-3.5 py-1.5 text-sm font-medium text-white transition-colors hover:bg-[#1765CC] dark:bg-[#8AB4F8] dark:text-[#131314] dark:hover:bg-[#A1C2FA]"
        >
          <Upload className="h-4 w-4 shrink-0" />
          <span className="hidden sm:inline">Open EEG File</span>
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          title={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          aria-label={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[#DADCE0] text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#1F1F1F] dark:border-[#3C4043] dark:text-[#9AA0A6] dark:hover:bg-[#282A2C] dark:hover:text-[#E3E3E3]"
        >
          {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </header>
  );
};
