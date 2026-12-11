import React, { useEffect, useRef, useState } from 'react';
import { RefreshCw, CheckCircle2, AlertTriangle, X, Clock, Terminal } from 'lucide-react';
import { UpdateCheckResponse } from '../types/api';
import { apiGet, apiPost } from '../utils/api';

interface UpdateMonitorProps {
  updateInfo: UpdateCheckResponse | null;
  checking: boolean;
  onRecheck: (force?: boolean) => Promise<void>;
  onSyncComplete: () => void;
}

export const UpdateMonitorDrawer: React.FC<
  UpdateMonitorProps & { open: boolean; onClose: () => void }
> = ({ open, onClose, updateInfo, checking, onRecheck, onSyncComplete }) => {
  const [syncing, setSyncing] = useState(false);
  const [syncMsg, setSyncMsg] = useState<string | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const webSyncEnabled = updateInfo?.web_sync_enabled !== false;

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, []);

  if (!open) return null;

  const handleSyncNow = async (force = false) => {
    if (!webSyncEnabled) return;
    setSyncing(true);
    setSyncMsg('Downloading latest Statistics Canada & OMAFA tables and rebuilding DuckDB...');
    try {
      await apiPost(`/api/updates/sync${force ? '?force=true' : ''}`);
      // Poll status until finished (cleaned up on unmount)
      const poll = async () => {
        try {
          const st = await apiGet<{ running: boolean; error: string | null; last_result: any }>(
            '/api/updates/status'
          );
          if (st.running) {
            pollTimerRef.current = window.setTimeout(poll, 2000);
          } else {
            pollTimerRef.current = null;
            setSyncing(false);
            if (st.error) {
              setSyncMsg(`Sync error: ${st.error}`);
            } else {
              setSyncMsg('Sync complete! All views refreshed with latest verified data.');
              await onRecheck(true);
              onSyncComplete();
            }
          }
        } catch (err: any) {
          pollTimerRef.current = null;
          setSyncing(false);
          setSyncMsg(`Sync status check failed: ${err.message}`);
        }
      };
      pollTimerRef.current = window.setTimeout(poll, 1500);
    } catch (e: any) {
      setSyncing(false);
      setSyncMsg(`Failed to start sync: ${e.message}`);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40 backdrop-blur-[1px]">
      <div className="w-full max-w-2xl bg-white h-full shadow-2xl flex flex-col">
        <div className="px-6 py-4 bg-[#334B58] text-white flex items-center justify-between">
          <div>
            <h2 className="font-display font-bold text-base">Data Freshness & Automated Update Monitor</h2>
            <p className="text-xs text-white/75 mt-0.5">
              Live check against Statistics Canada Web Data Service & Ontario Data Catalogue (OMAFA)
            </p>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded hover:bg-white/10 transition-colors"
            aria-label="Close update monitor"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-5 border-b border-[#E2DBD2] bg-[#FAF8F5] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            {updateInfo?.up_to_date ? (
              <CheckCircle2 className="w-5 h-5 text-[#334B58]" />
            ) : (
              <AlertTriangle className="w-5 h-5 text-[#D7182A]" />
            )}
            <div>
              <div className="text-sm font-display font-bold text-[#1A242B]">
                {updateInfo
                  ? updateInfo.up_to_date
                    ? `All ${updateInfo.total_sources} tracked sources are up to date`
                    : `${updateInfo.updates_count} source(s) have newer releases available`
                  : 'Checking remote release timestamps...'}
              </div>
              {updateInfo?.checked_at && (
                <div className="text-[11px] text-[#5B6B76] flex items-center gap-1 mt-0.5">
                  <Clock className="w-3 h-3" />
                  Last verified: {new Date(updateInfo.checked_at).toLocaleString('en-CA')}
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => onRecheck(webSyncEnabled)}
              disabled={checking || syncing}
              className="px-3 py-1.5 text-xs font-medium rounded border border-[#334B58] text-[#334B58] hover:bg-[#334B58] hover:text-white transition-colors disabled:opacity-50 inline-flex items-center gap-1.5"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${checking ? 'animate-spin' : ''}`} />
              Check Now
            </button>
            {webSyncEnabled && (
              <button
                onClick={() => handleSyncNow(false)}
                disabled={syncing}
                className="px-3.5 py-1.5 text-xs font-display font-bold rounded bg-[#D7182A] text-white hover:bg-[#DC4949] transition-colors disabled:opacity-50"
              >
                {syncing ? 'Syncing...' : 'Sync Outdated Sources'}
              </button>
            )}
          </div>
        </div>

        {syncMsg && (
          <div className="px-6 py-2.5 text-xs bg-[#EDE6DE] text-[#1A242B] border-b border-[#E2DBD2] font-medium">
            {syncMsg}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-6 space-y-5">
          {/* Automated Weekly Schedule instructions (local/admin environments only) */}
          {webSyncEnabled ? (
            <div className="rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] p-4">
              <div className="flex items-center gap-2 text-xs font-display font-bold text-[#334B58] uppercase tracking-wider">
                <Terminal className="w-4 h-4 text-[#D7182A]" />
                Automated Weekly Sync (Windows Task Scheduler)
              </div>
              <p className="text-xs text-[#5B6B76] mt-1.5 leading-relaxed">
                Statistics Canada publishes agricultural releases at 8:30 AM ET. Run this one-time PowerShell command
                to schedule automatic Monday 9:00 AM checks (add <code className="font-mono text-[#1A242B]">-AutoApply</code> to
                download and rebuild automatically):
              </p>
              <pre className="mt-2 p-2.5 rounded bg-[#22343E] text-[#EDE6DE] text-[11px] overflow-x-auto font-mono">
                .\scripts\register_auto_sync.ps1 -AutoApply
              </pre>
            </div>
          ) : (
            <div className="rounded-lg border border-[#E2DBD2] bg-[#FAF8F5] p-4 text-xs text-[#5B6B76] leading-relaxed">
              <strong className="font-display text-[#334B58]">Read-Only Public Deployment:</strong> Database refreshes
              are published centrally from verified Statistics Canada, Bank of Canada, and OMAFA releases. Live upstream
              status checks remain active below.
            </div>
          )}

          {/* Table of all 17 tracked sources */}
          <div>
            <h3 className="text-xs font-display font-bold uppercase tracking-wider text-[#5B6B76] mb-2.5">
              Tracked Official Data Feeds ({updateInfo?.sources.length ?? 0})
            </h3>
            <div className="border border-[#E2DBD2] rounded-lg overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#EDE6DE]/70 text-[#334B58] font-display text-[11px]">
                  <tr>
                    <th className="py-2 px-3">Table / Dataset</th>
                    <th className="py-2 px-2">Latest Period</th>
                    <th className="py-2 px-2">Remote Release</th>
                    <th className="py-2 px-3 text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2DBD2]/70">
                  {(updateInfo?.sources || []).map((s) => (
                    <tr key={s.source_id} className="hover:bg-[#FAF8F5]">
                      <td className="py-2 px-3">
                        <div className="font-medium text-[#1A242B]">{s.label}</div>
                        <div className="text-[10px] text-[#64748B]">
                          {s.table_number} · {s.frequency} · {s.row_count.toLocaleString('en-CA')} rows
                        </div>
                      </td>
                      <td className="py-2 px-2 tabular-nums text-[#334B58]">
                        {(s.local_end_date || '—').slice(0, 7)}
                      </td>
                      <td className="py-2 px-2 tabular-nums text-[#5B6B76]">
                        {(s.remote_release_time || '—').slice(0, 10)}
                      </td>
                      <td className="py-2 px-3 text-right">
                        {s.needs_update ? (
                          <span className="inline-flex px-2 py-0.5 rounded-full text-[10px] font-bold bg-[#D7182A]/15 text-[#D7182A]">
                            Update Available
                          </span>
                        ) : (
                          <span className="inline-flex px-2 py-0.5 rounded-full text-[10px] font-medium bg-[#334B58]/10 text-[#334B58]">
                            Current
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
