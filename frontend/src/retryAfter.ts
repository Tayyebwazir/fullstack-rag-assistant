/** Formats a rate-limit response using the server's remaining retry seconds. */
export function getRateLimitMessage(response: Pick<Response, 'status' | 'headers'>, detail: unknown): string | null {
  if (response.status !== 429) return null;

  const raw = response.headers.get('Retry-After');
  const seconds = raw === null ? NaN : Number(raw);
  if (!Number.isFinite(seconds) || seconds <= 0) {
    return typeof detail === 'string' && detail ? detail : 'Rate limit reached. Please try again later.';
  }

  const remaining = Math.ceil(seconds);
  const minutes = Math.floor(remaining / 60);
  const rest = remaining % 60;
  const parts = [];
  if (minutes) parts.push(`${minutes} minute${minutes === 1 ? '' : 's'}`);
  if (rest) parts.push(`${rest} second${rest === 1 ? '' : 's'}`);
  return `Rate limit reached. Try again in ${parts.join(' ')}.`;
}
