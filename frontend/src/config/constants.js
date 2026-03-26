export const TICKERS = [
  { code: "1120", name: "Al Rajhi Bank", sector: "Banking", description: "Large-cap Islamic bank sensitive to rates and domestic credit." },
  { code: "2010", name: "SABIC", sector: "Materials", description: "Petrochemicals and commodity-linked exposure." },
  { code: "2222", name: "Saudi Aramco", sector: "Energy", description: "Oil-price and geopolitical shock exposure." },
  { code: "4004", name: "Dallah Healthcare", sector: "Healthcare", description: "Defensive healthcare exposure." },
  { code: "4003", name: "eXtra", sector: "Consumer Discretionary", description: "Consumer demand and electronics retail exposure." },
  { code: "4110", name: "TAWUNIYA", sector: "Insurance", description: "Insurance and defensive financial exposure." },
  { code: "7010", name: "STC", sector: "Telecommunications", description: "Telecom and digital infrastructure exposure." },
  { code: "7203", name: "Elm", sector: "Software & Services", description: "Software and digital services exposure." },
];

export const DEFAULT_TICKER = "1120";
export const TICKER_MAP = Object.fromEntries(TICKERS.map((t) => [t.code, t]));
export const API_BASE_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";
