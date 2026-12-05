/** Shared Kompress 4-corner compression logo mark. */
export default function KompressMark({
  className,
  size = 20,
}: {
  className?: string;
  size?: number;
}) {
  return (
    <svg
      viewBox="0 0 24 24"
      width={size}
      height={size}
      className={className}
      aria-hidden="true"
    >
      <path
        d="M7.5 4.5v3.5H4M16.5 4.5v3.5H20M7.5 19.5V16H4M16.5 19.5V16H20"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
