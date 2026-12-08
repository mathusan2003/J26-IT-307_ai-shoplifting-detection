
import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  createContext,
  useContext,
} from "react";
import "./App.css";

const ShelfRiskContext = createContext([]);

function useShelfData() {
  return useContext(ShelfRiskContext);
}
const incidents = [
  {
    id: "INC_001",
    date: "2026-11-26 10:30",
    shelf: "SHELF_03",
    type: "Confirmed shoplifting",
    status: "Verified",
  },
];

const navItems = [
  { id: "dashboard", label: "Dashboard", icon: "▦" },
  { id: "risk", label: "Risk Prediction", icon: "◈" },
  { id: "shelf", label: "Shelf Analysis", icon: "▤" },
  { id: "recommendations", label: "Recommendations", icon: "✦" },
  { id: "history", label: "Incident History", icon: "▣" },
];

const getRiskClass = (level) => level.toLowerCase();

function Sidebar({ activePage, setActivePage }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">🛡</div>
        <div>
          <h2>AI Shoplifting</h2>
          <p>Detection System</p>
        </div>
      </div>

      <div className="nav-label">COMPONENT 4</div>

      <nav>
        {navItems.map((item) => (
          <button
            key={item.id}
            className={`nav-item ${
              activePage === item.id ? "active" : ""
            }`}
            onClick={() => setActivePage(item.id)}
          >
            <span>{item.icon}</span>
            {item.label}
          </button>
        ))}
      </nav>

      <div className="sidebar-footer">
        <span className="status-dot" />
        <div>
          <strong>Component 4</strong>
          <small>Historical Risk Prediction</small>
        </div>
      </div>
    </aside>
  );
}

function Header({ activePage }) {
  const currentPage = navItems.find(
    (item) => item.id === activePage
  );

  const descriptions = {
    dashboard: "Overview of historical incident patterns",
    risk: "Predicting future risk using historical data",
    shelf: "Detailed analysis of each shelf using historical patterns",
    recommendations: "Prevention actions based on historical risk",
    history: "Verified shoplifting incidents and historical records",
  };

  return (
    <header className="topbar">
      <div>
        <p className="eyebrow">AI SHOPLIFTING DETECTION · C4</p>
        <h1>{currentPage?.label}</h1>
        <p className="subtitle">
          {descriptions[activePage]}
        </p>
      </div>

      <div className="header-status-group">
        <span className="model-status">
          <span className="status-dot blue-dot" />
          Experimental Model
        </span>
        <span className="api-status">
          <span className="status-dot" />
          Ready
        </span>
      </div>
    </header>
  );
}

function StatCard({ icon, title, value, note, tone = "blue" }) {
  return (
    <div className={`stat-card stat-${tone}`}>
      <div className="stat-icon">{icon}</div>
      <div className="stat-content">
        <span>{title}</span>
        <strong>{value}</strong>
        <small>{note}</small>
      </div>
    </div>
  );
}

function RiskBadge({ level }) {
  return (
    <span className={`risk-badge ${getRiskClass(level)}`}>
      {level}
    </span>
  );
}

function ShelfMap({ onSelectShelf }) {
  const shelves = useShelfData();
  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <h2>▦ Shelf Layout – Shelf Risk Map</h2>
          <p>Historical risk score across configured shelves</p>
        </div>
        <span className="sample-tag">SAMPLE DATA</span>
      </div>

      {["AISLE_01", "AISLE_02"].map((aisle, aisleIndex) => (
        <div className="aisle-row" key={aisle}>
          <span className="aisle-label">
            {aisle.replace("_", " ")}
          </span>

          <div className="shelf-grid">
            {shelves
              .slice(aisleIndex * 5, aisleIndex * 5 + 5)
              .map((shelf) => (
                <button
                  key={shelf.id}
                  className={`shelf-box ${getRiskClass(
                    shelf.level
                  )} ${shelf.incidents ? "has-incident" : ""}`}
                  onClick={() => onSelectShelf?.(shelf.id)}
                  title={`Open analysis for ${shelf.id}`}
                >
                  <strong>{shelf.id}</strong>
                  <span>{shelf.score.toFixed(1)}</span>
                  <small>{shelf.level}</small>
                </button>
              ))}
          </div>
        </div>
      ))}

      <div className="risk-legend">
        <span><i className="legend-dot low-dot" /> Low (0–29)</span>
        <span><i className="legend-dot medium-dot" /> Medium (30–59)</span>
        <span><i className="legend-dot high-dot" /> High (60-100)</span>
      </div>
    </section>
  );
}

function RiskDistribution() {
  const shelves = useShelfData();
  const counts = {
  HIGH: shelves.filter((s) => s.level === "HIGH").length,
  MEDIUM: shelves.filter((s) => s.level === "MEDIUM").length,
  LOW: shelves.filter((s) => s.level === "LOW").length,
};
  return (
    <section className="panel distribution-panel">
      <div className="panel-heading">
        <div>
          <h2>◉ Risk Level Distribution</h2>
          <p>Distribution across all shelves</p>
        </div>
      </div>

      <div className="distribution-content">
        <div className="donut-chart">
          <div className="donut-inner">
            <strong>{shelves.length}</strong>
            <span>Shelves</span>
          </div>
        </div>

        <div className="distribution-legend">
          <div>
            <i className="legend-dot high-dot" />
            <span>High</span>
            <strong>{counts.HIGH} ({Math.round(counts.HIGH / shelves.length * 100)}%)</strong>
          </div>
          <div>
            <i className="legend-dot medium-dot" />
            <span>Medium</span>
            <strong>{counts.MEDIUM} ({Math.round(counts.MEDIUM / shelves.length * 100)}%)</strong>
          </div>
          <div>
            <i className="legend-dot low-dot" />
            <span>Low</span>
            <strong>{counts.LOW} ({Math.round(counts.LOW / shelves.length * 100)}%)</strong>
          </div>
        </div>
      </div>
    </section>
  );
}

function ShelfRiskTable({ onSelectShelf }) {
  const shelves = useShelfData();
  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <h2>▤ Shelf-wise Risk Prediction</h2>
          <p>Risk score, level and historical explanation</p>
        </div>
      </div>

      <div className="table-wrapper">
        <table>
          <thead>
            <tr>
              <th>Shelf ID</th>
              <th>Risk Score</th>
              <th>Risk Level</th>
              <th>Explanation (Summary)</th>
            </tr>
          </thead>
          <tbody>
            {shelves.map((shelf) => (
              <tr key={shelf.id}>
                <td>
                  <button
                    className="table-link"
                    onClick={() => onSelectShelf?.(shelf.id)}
                  >
                    {shelf.id}
                  </button>
                </td>
                <td>{shelf.score.toFixed(1)}</td>
                <td><RiskBadge level={shelf.level} /></td>
                <td className="explanation-cell">
                  {shelf.incidents > 0
                    ? `${shelf.incidents} verified incident on this shelf.`
                    : `No verified incident on this shelf.`}
                  {" "}1 incident across the shop during the same hour.
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Dashboard({ setActivePage }) {
  const shelves = useShelfData();
  return (
    <>
      <section className="stats-grid">
        <StatCard
          icon="▦"
          title="Total Shelves"
          value={shelves.length}
          note="Configured shop locations"
          tone="blue"
        />
        <StatCard
          icon="▤"
          title="Historical Incidents"
          value={incidents.length}
          note="Available incident records"
          tone="purple"
        />
        <StatCard
          icon="△"
          title="High Risk Shelves"
          value={shelves.filter((shelf) => shelf.level === "HIGH").length}
          note="Based on current output"
          tone="red"
        />
        <StatCard
          icon="✓"
          title="Model Status"
          value="Ready"
          note="Experimental model"
          tone="green"
        />
      </section>

      <div className="dashboard-grid">
        <ShelfMap onSelectShelf={() => setActivePage("shelf")} />
        <RiskDistribution />
      </div>

      <ShelfRiskTable onSelectShelf={() => setActivePage("shelf")} />
    </>
  );
}

function RiskPrediction({ setActivePage }) {
  const shelves = useShelfData();
  const [forecast, setForecast] = useState(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState("");

  const loadForecast = useCallback(async () => {
    setForecastLoading(true);
    setForecastError("");

    try {
      // Use tomorrow's local date for the next-day forecast.
      const predictionDate = "2024-12-22";

      // This area must exist in the historical dataset.
      const area = "Central";
      const query = new URLSearchParams({ area, date: predictionDate });

      // First retrieve real historical counts from the backend CSV.
      const countsResponse = await fetch(
        `http://127.0.0.1:8000/api/historical-counts?${query.toString()}`
      );

      if (!countsResponse.ok) {
        const errorData = await countsResponse.json().catch(() => ({}));
        throw new Error(errorData.detail || "Unable to load historical counts");
      }

      const historicalCounts = await countsResponse.json();

      // Then send those counts to the trained next-day prediction model.
      const predictionResponse = await fetch(
        "http://127.0.0.1:8000/api/predict/historical",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            area,
            date: predictionDate,
            previous_day_count: historicalCounts.previous_day_count,
            previous_7_day_count: historicalCounts.previous_7_day_count,
          }),
        }
      );

      if (!predictionResponse.ok) {
        const errorData = await predictionResponse.json().catch(() => ({}));
        throw new Error(errorData.detail || "Unable to generate prediction");
      }

      const prediction = await predictionResponse.json();
      setForecast({ ...historicalCounts, ...prediction });
    } catch (error) {
      setForecast(null);
      setForecastError(
        error instanceof Error ? error.message : "An unexpected error occurred"
      );
    } finally {
      setForecastLoading(false);
    }
  }, []);

  useEffect(() => {
    loadForecast();
  }, [loadForecast]);

  const riskItems = [...shelves].sort(
  (a, b) => b.score - a.score
);

const highRisk = riskItems.filter(
  (shelf) => shelf.level === "HIGH"
);

const mediumRisk = riskItems.filter(
  (shelf) => shelf.level === "MEDIUM"
);
const highestShelf = riskItems[0];


  return (
    <>
      <section className="panel" style={{ marginBottom: "24px" }}>
        <div className="panel-heading">
          <div>
            <h2>Historical Incident Forecast</h2>
            <p>
              Next-day area-level incident forecast using historical counts and
              the trained Random Forest model.
            </p>
          </div>
          <span className="sample-tag">API CONNECTED</span>
        </div>

        {forecastLoading && (
          <p role="status">Loading historical data and generating forecast...</p>
        )}

        {forecastError && (
          <div className="info-box" role="alert">
            <strong>Forecast unavailable</strong>
            <p>{forecastError}</p>
            <p>Check that the FastAPI server is running at 127.0.0.1:8000.</p>
          </div>
        )}

        {forecast && !forecastLoading && (
          <>
            <div className="risk-kpi-grid">
              <div className="risk-kpi-card">
                <span className="risk-kpi-label">Area</span>
                <strong>{forecast.area}</strong>
                <small>Historical dataset area</small>
              </div>
              <div className="risk-kpi-card">
                <span className="risk-kpi-label">Prediction Date</span>
                <strong>{forecast.prediction_date}</strong>
                <small>Next-day forecast</small>
              </div>
              <div className="risk-kpi-card">
                <span className="risk-kpi-label">Previous Day</span>
                <strong>{forecast.previous_day_count}</strong>
                <small>Historical incidents</small>
              </div>
              <div className="risk-kpi-card">
                <span className="risk-kpi-label">Previous 7 Days</span>
                <strong>{forecast.previous_7_day_count}</strong>
                <small>Historical incidents</small>
              </div>
            </div>

            <div style={{ marginTop: "24px" }}>
              <span className="risk-kpi-label">
                Predicted Next-day Incidents
              </span>
              <h2 style={{ margin: "8px 0" }}>
                {forecast.predicted_incident_count} incidents
              </h2>
              <small>{forecast.prediction_type}</small>
            </div>
          </>
        )}

        <button
          type="button"
          className="risk-detail-button"
          onClick={loadForecast}
          disabled={forecastLoading}
          style={{ marginTop: "20px", opacity: forecastLoading ? 0.65 : 1 }}
        >
          {forecastLoading ? "Refreshing..." : "Refresh Forecast"}
        </button>

        <p style={{ marginTop: "14px", fontSize: "12px", color: "#778197" }}>
          This is an area-level forecast from the historical crime dataset. It is
          not a shelf-level risk prediction or a probability of theft.
        </p>
      </section>

      <section className="risk-page-intro">
        <div>
          <span className="risk-intro-label">HISTORICAL PATTERN ANALYSIS</span>
          <h2>Future Risk Assessment</h2>
          <p>
            Review shelf-level risk scores derived from available historical
            incident patterns.
          </p>
        </div>

        <div className="risk-intro-badge">
          <span className="status-dot blue-dot" />
          Experimental prediction
        </div>
      </section>

      <section className="risk-kpi-grid">
        <div className="risk-kpi-card">
          <span className="risk-kpi-label">Shelves Assessed</span>
          <strong>{riskItems.length}</strong>
          <small>Configured locations</small>
        </div>

        <div className="risk-kpi-card risk-kpi-high">
          <span className="risk-kpi-label">High Risk</span>
          <strong>{highRisk.length}</strong>
          <small>Score ≥ 60</small>
        </div>

        <div className="risk-kpi-card risk-kpi-medium">
          <span className="risk-kpi-label">Medium Risk</span>
          <strong>{mediumRisk.length}</strong>
         <small>Score ≥ 30 and &lt; 60</small>
        </div>

        <div className="risk-kpi-card">
          <span className="risk-kpi-label">Incident Records</span>
          <strong>{incidents.length}</strong>
          <small>Available historical data</small>
        </div>
      </section>

      <section className="risk-feature-panel">
        <div className="risk-feature-heading">
          <div>
            <span className="risk-intro-label">PRIORITY LOCATION</span>
            <h3>Highest Risk Shelf</h3>
            <p>
              Shelf with the highest current risk score among configured
              locations.
            </p>
          </div>
          <RiskBadge level={highestShelf.level} />
        </div>

        <div className="risk-feature-content">
          <div className="risk-feature-location">
            <span className="risk-location-icon">▦</span>
            <div>
              <strong>{highestShelf.id}</strong>
              <span>{highestShelf.aisle.replace("_", " ")}</span>
            </div>
          </div>

          <div className="risk-score-display">
            <span>Risk Score</span>
            <strong>{highestShelf.score.toFixed(1)}</strong>
          </div>

          <div className="risk-score-track">
            <div
              className={`risk-score-fill risk-${getRiskClass(highestShelf.level)}`}
              style={{ width: `${Math.min(highestShelf.score, 100)}%` }}
            />
          </div>

          <div className="risk-score-scale">
            <span>0</span>
            <span>50</span>
            <span>100</span>
          </div>

          <button
            className="risk-detail-button"
            onClick={() => setActivePage("shelf")}
          >
            View Shelf Analysis →
          </button>
        </div>
      </section>

      <section className="panel risk-ranking-panel">
        <div className="panel-heading">
          <div>
            <h2>Risk Ranking</h2>
            <p>Shelves ranked from highest to lowest current risk score.</p>
          </div>
          <span className="sample-tag">SAMPLE DATA</span>
        </div>

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Rank</th>
                <th>Shelf</th>
                <th>Aisle</th>
                <th>Risk Score</th>
                <th>Risk Level</th>
                <th>Analysis</th>
              </tr>
            </thead>
            <tbody>
              {riskItems.map((shelf, index) => (
                <tr key={shelf.id}>
                  <td>
                    <span className="risk-rank">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                  </td>
                  <td>
                    <strong className="risk-table-shelf">{shelf.id}</strong>
                  </td>
                  <td>{shelf.aisle.replace("_", " ")}</td>
                  <td>
                    <div className="risk-table-score">
                      <strong>{shelf.score.toFixed(1)}</strong>
                      <div className="risk-mini-track">
                        <div
                          className={`risk-mini-fill risk-${getRiskClass(shelf.level)}`}
                          style={{ width: `${Math.min(shelf.score, 100)}%` }}
                        />
                      </div>
                    </div>
                  </td>
                  <td>
                    <RiskBadge level={shelf.level} />
                  </td>
                  <td>
                    <button
                      className="table-link"
                      onClick={() => setActivePage("shelf")}
                    >
                      View details
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="risk-note-panel">
        <div className="risk-note-icon">i</div>
        <div>
          <strong>Research interpretation</strong>
          <p>
            Risk scores represent experimental relative risk estimates based on
            available historical patterns. They are not confirmed theft
            probabilities or proof of suspicious activity.
          </p>
        </div>
      </section>
    </>
  );
}

function MiniBarChart({ selectedShelf }) {
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  const values = selectedShelf === "SHELF_03"
    ? [0, 0, 0, 1, 0, 0, 0]
    : [0, 0, 0, 0, 0, 0, 0];

  return (
    <div className="chart-area">
      <div className="chart-y-label">Incidents</div>
      <div className="chart-bars">
        {days.map((day, index) => (
          <div className="chart-column" key={day}>
            <div className="bar-track">
              <div
                className="chart-bar"
                style={{ height: `${Math.max(values[index] * 65, 3)}%` }}
                title={`${values[index]} incidents`}
              />
            </div>
            <span>{day}</span>
          </div>
        ))}
      </div>
    </div>
  );
}


function ShelfAnalysis() {
  const shelves = useShelfData();
  const [selectedShelf, setSelectedShelf] = useState("SHELF_03");

  const shelf = shelves.find((item) => item.id === selectedShelf);

  if (!shelf) {
    return <section className="panel">No shelf data available.</section>;
  }

  return (
    <section className="panel">
      <div className="filter-row">
        <div className="filter-field">
          <label className="field-label" htmlFor="shelf-select">
            Select Shelf
          </label>
          <select
            id="shelf-select"
            value={selectedShelf}
            onChange={(event) => setSelectedShelf(event.target.value)}
          >
            {shelves.map((item) => (
              <option key={item.id} value={item.id}>
                {item.id}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="shelf-analysis-heading">
        <h2>Shelf: {shelf.id}</h2>
        <div className="analysis-badges">
          <span className="score-badge">
            Risk Score: {shelf.score.toFixed(1)}
          </span>
          <RiskBadge level={shelf.level} />
        </div>
      </div>

      <div className="shelf-analysis-grid">
        <div className="shelf-details">
          <div className="detail-row">
            <span>Total Incidents </span>
            <strong>{shelf.incidents}</strong>
          </div>

          <div className="detail-row">
            <span>Days With Incidents</span>
            <strong>{shelf.incidentDays}</strong>
          </div>

          <div className="detail-row">
            <span>Days Without Incidents</span>
            <strong>{shelf.zeroIncidentDays}</strong>
          </div>

          <div className="detail-row">
            <span>Total Dataset Days</span>
            <strong>{shelf.totalDays}</strong>
          </div>
        </div>

        <div className="pattern-chart-panel">
          <h3>Incident Data Summary</h3>
          <p>
            {shelf.incidents} incidents recorded across{" "}
            {shelf.totalDays} dataset days.
          </p>
          <p>
            Incident days: {shelf.incidentDays} / {shelf.totalDays}
          </p>
        </div>
      </div>

      <div className="info-box">
        <h3>ⓘ Analysis Summary</h3>
        <p>
          {shelf.id} has a risk score of {shelf.score.toFixed(1)}
          and is classified as {shelf.level}.
        </p>
       
      </div>
    </section>
  );
}


function Recommendations() {
  const shelves = useShelfData();

  const high = shelves.filter((s) => s.level === "HIGH").length;
  const medium = shelves.filter((s) => s.level === "MEDIUM").length;
  const low = shelves.filter((s) => s.level === "LOW").length;

  const getRecommendations = (shelf) => {
    if (shelf.level === "HIGH") {
      return [
        `Prioritise staff monitoring near ${shelf.id}.`,
        "Review camera coverage and visibility in this area.",
        "Conduct regular stock checks for this shelf.",
      ];
    }

    if (shelf.level === "MEDIUM") {
      return [
        `Increase routine monitoring near ${shelf.id}.`,
        "Check camera visibility and shelf arrangement.",
      ];
    }

    return [
      `Continue normal monitoring near ${shelf.id}.`,
      "Maintain regular stock and camera checks.",
    ];
  };

  return (
    <>
      <section className="recommendation-summary">
        <div className="recommendation-summary-card low-summary">
          <span className="summary-symbol">✓</span>
          <div>
            <span>Low Risk Shelves</span>
            <strong>{low}</strong>
            <small>Continue normal monitoring</small>
          </div>
        </div>

        <div className="recommendation-summary-card medium-summary">
          <span className="summary-symbol">△</span>
          <div>
            <span>Medium Risk Shelves</span>
            <strong>{medium}</strong>
            <small>Increase monitoring</small>
          </div>
        </div>

        <div className="recommendation-summary-card high-summary">
          <span className="summary-symbol">!</span>
          <div>
            <span>High Risk Shelves</span>
            <strong>{high}</strong>
            <small>Prioritise preventive action</small>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h2>✦ Shelf-wise Recommendations</h2>
            <p>Preventive actions generated from shelf risk levels</p>
          </div>
          <span className="sample-tag">SYNTHETIC DATA</span>
        </div>

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Shelf ID</th>
                <th>Risk Score</th>
                <th>Risk Level</th>
                <th>Recommended Actions</th>
              </tr>
            </thead>

            <tbody>
              {shelves.map((shelf) => (
                <tr key={shelf.id}>
                  <td>{shelf.id}</td>
                  <td>{shelf.score.toFixed(1)}</td>
                  <td>
                    <RiskBadge level={shelf.level} />
                  </td>
                  <td>
                    <ul className="action-list">
                      {getRecommendations(shelf).map((action, index) => (
                        <li key={index}>{action}</li>
                      ))}
                    </ul>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="info-box">
          <p>
            These are preventive suggestions based on experimental
            synthetic shelf-risk data. They do not represent confirmed
            shoplifting incidents.
          </p>
        </div>
      </section>
    </>
  );
}



function IncidentHistory() {
  const shelves = useShelfData();
  const [shelfFilter, setShelfFilter] = useState("all");
  const [timeRange, setTimeRange] = useState("7");

  const filteredIncidents = useMemo(() => {
    const now = new Date();
    const startDate = new Date(now);
    startDate.setDate(now.getDate() - Number(timeRange));

    return incidents.filter((incident) => {
      const incidentDate = new Date(
        incident.date.replace(" ", "T")
      );

      const matchesShelf =
        shelfFilter === "all" || incident.shelf === shelfFilter;

      const matchesDate =
        !isNaN(incidentDate.getTime()) &&
        incidentDate >= startDate &&
        incidentDate <= now;

      return matchesShelf && matchesDate;
    });
  }, [shelfFilter, timeRange]);

  const shelfCounts = {};
  const hourCounts = {};

  filteredIncidents.forEach((incident) => {
    shelfCounts[incident.shelf] =
      (shelfCounts[incident.shelf] || 0) + 1;

    const hour = incident.date.substring(11, 13);
    hourCounts[hour] = (hourCounts[hour] || 0) + 1;
  });

  const mostAffectedShelf =
    Object.keys(shelfCounts).length > 0
      ? Object.keys(shelfCounts).reduce((a, b) =>
          shelfCounts[a] >= shelfCounts[b] ? a : b
        )
      : "—";

  const mostCommonHour =
    Object.keys(hourCounts).length > 0
      ? Object.keys(hourCounts).reduce((a, b) =>
          hourCounts[a] >= hourCounts[b] ? a : b
        )
      : null;

  const formatHour = (hour) => {
    if (hour === null) return "—";

    const start = Number(hour);
    const end = (start + 1) % 24;

    return `${String(start).padStart(2, "0")}:00 – ${String(end).padStart(2, "0")}:00`;
  };

  return (
    <section className="panel">
      <div className="filter-row history-filters">
        <div className="filter-field">
          <label className="field-label" htmlFor="history-shelf">
            Filter by Shelf
          </label>
          <select
            id="history-shelf"
            value={shelfFilter}
            onChange={(event) => setShelfFilter(event.target.value)}
          >
            <option value="all">All Shelves</option>
            {shelves.map((shelf) => (
              <option key={shelf.id} value={shelf.id}>
                {shelf.id}
              </option>
            ))}
          </select>
        </div>

        <div className="filter-field">
          <label className="field-label" htmlFor="history-range">
            Time Range
          </label>
          <select
            id="history-range"
            value={timeRange}
            onChange={(event) => setTimeRange(event.target.value)}
          >
            <option value="7">Last 7 Days</option>
            <option value="30">Last 30 Days</option>
            <option value="90">Last 90 Days</option>
          </select>
        </div>

        <button
          className="refresh-button"
          onClick={() => {
            setShelfFilter("all");
            setTimeRange("7");
          }}
        >
          ↻ Reset Filters
        </button>
      </div>

      <section className="history-summary">
        <div className="history-summary-item">
          <span>▤ Total Incidents</span>
          <strong>{filteredIncidents.length}</strong>
        </div>

        <div className="history-summary-item">
          <span>▣ Most Affected Shelf</span>
          <strong>{mostAffectedShelf}</strong>
        </div>

        <div className="history-summary-item">
          <span>◷ Most Common Hour</span>
          <strong>{formatHour(mostCommonHour)}</strong>
        </div>
      </section>

      <div className="panel-heading incident-heading">
        <div>
          <h2>▣ Incident Records</h2>
          <p>Available sample verified incident records</p>
        </div>
        <span className="sample-tag">SAMPLE RECORD</span>
      </div>

      <div className="table-wrapper">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Date & Time</th>
              <th>Shelf ID</th>
              <th>Incident Type</th>
              <th>Status</th>
            </tr>
          </thead>

          <tbody>
            {filteredIncidents.length ? (
              filteredIncidents.map((incident, index) => (
                <tr key={incident.id}>
                  <td>{index + 1}</td>
                  <td>{incident.date}</td>
                  <td>{incident.shelf}</td>
                  <td>{incident.type}</td>
                  <td><RiskBadge level="LOW" /></td>
                </tr>
              ))
            ) : (
              <tr>
                <td colSpan="5" className="empty-row">
                  No incident records found for this filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}


function App() {
  const [activePage, setActivePage] = useState("risk");
  const [shelves, setShelves] = useState([]);
  const [shelfLoading, setShelfLoading] = useState(true);
  const [shelfError, setShelfError] = useState("");

  useEffect(() => {
    async function loadShelfRisk() {
      try {
        const response = await fetch(
          "http://127.0.0.1:8000/api/shelf-risk"
        );

        if (!response.ok) {
          throw new Error("Unable to load shelf risk data.");
        }

        const data = await response.json();

        const formattedShelves = data.risk_predictions.map((item) => {
          const shelfNumber = Number(item.shelf_id.split("_")[1]);

          return {
  id: item.shelf_id,
  aisle: shelfNumber <= 5 ? "AISLE_01" : "AISLE_02",
  score: item.risk_score,
  level: item.risk_level,
  incidents: item.total_incidents,
  totalDays: item.total_days,
  incidentDays: item.incident_days,
  zeroIncidentDays: item.zero_incident_days,
  explanation: `${item.total_incidents} incidents across ${item.total_days} days.`,
  dataSource: item.data_source,
};
        });

        setShelves(formattedShelves);
      } catch (error) {
        setShelfError(error.message);
      } finally {
        setShelfLoading(false);
      }
    }

    loadShelfRisk();
  }, []);

  const pageContent = {
    dashboard: <Dashboard setActivePage={setActivePage} />,
    risk: <RiskPrediction setActivePage={setActivePage} />,
    shelf: <ShelfAnalysis />,
    recommendations: <Recommendations />,
    history: <IncidentHistory />,
  };

  if (shelfLoading) {
    return <p>Loading shelf risk data...</p>;
  }

  if (shelfError) {
    return <p role="alert">Shelf data error: {shelfError}</p>;
  }

  return (
    <ShelfRiskContext.Provider value={shelves}>
      <div className="app-layout">
        <Sidebar
          activePage={activePage}
          setActivePage={setActivePage}
        />

        <main className="main-content">
          <Header activePage={activePage} />

          <div className="page-content">
            {pageContent[activePage]}
          </div>

          <footer>
            C4 · Historical Risk Prediction · Experimental output
          </footer>
        </main>
      </div>
    </ShelfRiskContext.Provider>
  );
}

export default App;