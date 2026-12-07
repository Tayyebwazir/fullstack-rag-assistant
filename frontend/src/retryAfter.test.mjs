import assert from 'node:assert/strict';
import test from 'node:test';
import { getRateLimitMessage } from './retryAfter.ts';

const response = (status, retryAfter) => ({
  status,
  headers: new Headers(retryAfter === undefined ? {} : { 'Retry-After': retryAfter }),
});

test('shows the retry time from a 429 response', () => {
  assert.equal(getRateLimitMessage(response(429, '37'), 'Rate limit exceeded'),
    'Rate limit reached. Try again in 37 seconds.');
  assert.equal(getRateLimitMessage(response(429, '125'), 'Rate limit exceeded'),
    'Rate limit reached. Try again in 2 minutes 5 seconds.');
});

test('keeps existing error detail when the retry header is absent or invalid', () => {
  assert.equal(getRateLimitMessage(response(429), 'Rate limit exceeded'), 'Rate limit exceeded');
  assert.equal(getRateLimitMessage(response(429, 'invalid'), 'Rate limit exceeded'), 'Rate limit exceeded');
});

test('leaves non-429 responses to the existing error handler', () => {
  assert.equal(getRateLimitMessage(response(503, '37'), 'Server unavailable'), null);
});
