"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { SessionUser } from "@/lib/types";

type SessionValue = {
  user: SessionUser | null;
  loading: boolean;
  refresh: () => Promise<void>;
  logout: () => Promise<void>;
};

const SessionContext = createContext<SessionValue>({
  user: null,
  loading: true,
  refresh: async () => undefined,
  logout: async () => undefined,
});

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<SessionUser | null | undefined>(undefined);

  const refresh = useCallback(async () => {
    try {
      setUser(await api<SessionUser>("/api/auth/me"));
    } catch {
      setUser(null);
    }
  }, []);

  useEffect(() => {
    let stop = false;
    api<SessionUser>("/api/auth/me")
      .then((body) => {
        if (!stop) setUser(body);
      })
      .catch(() => {
        if (!stop) setUser(null);
      });
    return () => {
      stop = true;
    };
  }, []);

  const logout = useCallback(async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch {
      /* 会话已经失效时仍然离开 */
    }
    setUser(null);
  }, []);

  return (
    <SessionContext.Provider value={{ user: user ?? null, loading: user === undefined, refresh, logout }}>
      {children}
    </SessionContext.Provider>
  );
}

export function useSession() {
  return useContext(SessionContext);
}
