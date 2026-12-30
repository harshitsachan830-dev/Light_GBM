export default function SubTabs({ items, active, onChange }) {
  return (
    <div
      role="tablist"
      style={{
        display: "flex",
        flexWrap: "wrap",
        gap: 6,
        padding: "6px",
        background: "#FFFFFF",
        border: "1px solid #E2E8F0",
        borderRadius: 10,
        boxShadow: "0 1px 2px rgba(15,23,42,0.04)",
      }}
    >
      {items.map((item) => {
        const isActive = active === item.id;
        return (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={isActive}
            onClick={() => onChange(item.id)}
            style={{
              padding: "6px 12px",
              borderRadius: 7,
              border: isActive ? "1px solid #2563EB" : "1px solid transparent",
              background: isActive ? "#EFF6FF" : "transparent",
              color: isActive ? "#1D4ED8" : "#475569",
              fontSize: 12,
              fontWeight: isActive ? 700 : 600,
              cursor: "pointer",
              transition: "all 0.15s ease",
              whiteSpace: "nowrap",
            }}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );
}
