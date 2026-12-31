import React, { useCallback, useEffect, useState } from "react";
import { HomePage } from "./pages/HomePage";
import { LoginPage } from "./pages/LoginPage";
import { LedgerPage as FeaturesPage } from "./pages/LedgerPage";
import { ledgerCheckSession } from "./services/apiClient";

function normalizePath(raw: string): string {
  const cleaned = (raw || "/").replace(/\/+$/, "") || "/";
  if (cleaned === "/login") return "/login";
  if (cleaned === "/features" || cleaned === "/ledger") return "/features";
  return "/";
}

export const App: React.FC = () => {
  const [route, setRoute] = useState<string>(() => {
    const normalized = normalizePath(window.location.pathname);
    if (window.location.pathname.replace(/\/+$/, "") === "/ledger") {
      window.history.replaceState({}, "", "/features");
    }
    return normalized;
  });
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

  // Auth gate whenever entering /features
  useEffect(() => {
    if (route !== "/features") return;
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

  if (route === "/features") {
    if (authenticated !== true) {
      return null;
    }
    return (
      <FeaturesPage
        onNavigate={navigate}
        onUnauthenticated={() => setAuthenticated(false)}
      />
    );
  }

  return <HomePage onNavigate={navigate} />;
};

export default App;
