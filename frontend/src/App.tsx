import React, { useCallback, useEffect, useState } from "react";
import { HomePage } from "./pages/HomePage";
import { LoginPage } from "./pages/LoginPage";
import { LedgerPage } from "./pages/LedgerPage";
import { ledgerCheckSession } from "./services/apiClient";

function normalizePath(raw: string): string {
  const cleaned = (raw || "/").replace(/\/+$/, "") || "/";
  if (cleaned === "/login" || cleaned === "/ledger") {
    return cleaned;
  }
  return "/";
}

export const App: React.FC = () => {
  const [route, setRoute] = useState<string>(() => normalizePath(window.location.pathname));
  const [authenticated, setAuthenticated] = useState<boolean | null>(null);

  const navigate = useCallback((nextPath: string) => {
    const normalized = normalizePath(nextPath);
    if (window.location.pathname !== normalized) {
      window.history.pushState({}, "", normalized);
    }
    setRoute(normalized);
  }, []);

  useEffect(() => {
    const onPopState = () => {
      setRoute(normalizePath(window.location.pathname));
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  // Auth gate whenever entering /ledger
  useEffect(() => {
    if (route !== "/ledger") return;
    if (authenticated === true) return;
    let active = true;
    void ledgerCheckSession().then((res) => {
      if (!active) return;
      if (res.authenticated) {
        setAuthenticated(true);
      } else {
        setAuthenticated(false);
        window.history.replaceState({}, "", "/login");
        setRoute("/login");
      }
    });
    return () => {
      active = false;
    };
  }, [route, authenticated]);

  if (route === "/login") {
    return (
      <LoginPage
        onNavigate={navigate}
        onAuthenticated={() => setAuthenticated(true)}
      />
    );
  }

  if (route === "/ledger") {
    if (authenticated !== true) {
      return null;
    }
    return (
      <LedgerPage
        onNavigate={navigate}
        onUnauthenticated={() => setAuthenticated(false)}
      />
    );
  }

  return <HomePage onNavigate={navigate} />;
};

export default App;
