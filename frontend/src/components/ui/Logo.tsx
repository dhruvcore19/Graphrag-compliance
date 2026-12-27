interface LogoProps {
  compact?: boolean
}

export function Logo({ compact = false }: LogoProps) {
  return (
    <div className="flex items-center gap-2.5 select-none">
      <svg
        width="26"
        height="26"
        viewBox="0 0 28 28"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect
          x="1"
          y="1"
          width="26"
          height="26"
          rx="6"
          fill="#131519"
          stroke="rgba(255,255,255,0.12)"
        />
        <line
          x1="9"
          y1="8.5"
          x2="9"
          y2="19.5"
          stroke="#F4F2ED"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
        <line
          x1="9"
          y1="19.5"
          x2="19.5"
          y2="19.5"
          stroke="#C9A66B"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
        <line
          x1="9"
          y1="8.5"
          x2="18.5"
          y2="12.5"
          stroke="#38BDF8"
          strokeWidth="1.1"
          strokeOpacity="0.85"
        />
        <line
          x1="18.5"
          y1="12.5"
          x2="19.5"
          y2="19.5"
          stroke="rgba(255,255,255,0.28)"
          strokeWidth="1.1"
        />
        <circle cx="9" cy="8.5" r="2.2" fill="#F4F2ED" />
        <circle cx="9" cy="19.5" r="2.2" fill="#C9A66B" />
        <circle cx="19.5" cy="19.5" r="2.2" fill="#C9A66B" />
        <circle cx="18.5" cy="12.5" r="2" fill="#38BDF8" />
      </svg>

      {!compact && (
        <div className="leading-none">
          <div className="text-[13px] font-semibold tracking-[0.14em] text-[#F4F2ED]">
            LEXGRAPH
          </div>
          <div className="mt-1 text-[10px] font-normal tracking-[0.04em] text-[#9A9DA5]">
            Legal Intelligence
          </div>
        </div>
      )}
    </div>
  )
}
