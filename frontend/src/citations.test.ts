import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { formatNumberedCitations } from './citations.ts';

describe('formatNumberedCitations', () => {
  it('replaces full inline citations with numbered [1], [2] and deduplicates identical doc+page', () => {
    const text =
      'Attention uses softmax [Document: Attention is all you need.pdf | Page: 4]. ' +
      'Heads are concatenated [Document: Attention is all you need.pdf | Page: 5]. ' +
      'Again on page 4 [Document: Attention is all you need.pdf | Page: 4].';

    const sources = [
      { source: 'Attention is all you need.pdf', page: 4, chunk_index: 0, content: 'p4' },
      { source: 'Attention is all you need.pdf', page: 5, chunk_index: 1, content: 'p5' },
      { source: 'Attention is all you need.pdf', page: 4, chunk_index: 2, content: 'p4 duplicate' },
    ];

    const { formattedText, uniqueSources } = formatNumberedCitations(text, sources);

    assert.equal(
      formattedText,
      'Attention uses softmax [1]. Heads are concatenated [2]. Again on page 4 [1].',
    );
    assert.equal(uniqueSources.length, 2);
    assert.equal(uniqueSources[0].page, 4);
    assert.equal(uniqueSources[1].page, 5);
  });

  it('orders uniqueSources by first citation appearance and preserves unreferenced unique sources once', () => {
    const text = 'Claim from page 5 [Document: paper.pdf | Page: 5].';
    const sources = [
      { source: 'paper.pdf', page: 4, content: 'p4' },
      { source: 'paper.pdf', page: 5, content: 'p5' },
      { source: 'paper.pdf', page: 5, content: 'p5 dup' },
    ];

    const { formattedText, uniqueSources } = formatNumberedCitations(text, sources);
    assert.equal(formattedText, 'Claim from page 5 [1].');
    assert.equal(uniqueSources.length, 2);
    assert.equal(uniqueSources[0].page, 5);
    assert.equal(uniqueSources[1].page, 4);
  });

  it('does not number unvalidated inline citations when sources list does not contain them', () => {
    const text = 'Valid [Document: paper.pdf | Page: 4] and fake [Document: fake.pdf | Page: 99].';
    const sources = [{ source: 'paper.pdf', page: 4, content: 'p4' }];

    const { formattedText, uniqueSources } = formatNumberedCitations(text, sources);
    assert.equal(formattedText, 'Valid [1] and fake [Document: fake.pdf | Page: 99].');
    assert.equal(uniqueSources.length, 1);
  });
});
