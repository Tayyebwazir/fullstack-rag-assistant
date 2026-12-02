export interface CitedChunk {
  source: string;
  page: number;
  chunk_index?: number;
  content: string;
}

export interface NumberedCitationResult<T extends CitedChunk = CitedChunk> {
  formattedText: string;
  uniqueSources: T[];
}

const INLINE_CITATION_REGEX =
  /\[\s*Document\s*:\s*([^|\]]+?)\s*\|\s*Pages?\s*:\s*(\d+)\s*\]|[\(\[]\s*([^\[\]\(\),]+?\.[a-zA-Z0-9]{2,5})\s*,\s*(?:p\.?|page)\s*(\d+)\s*[\)\]]|([A-Za-z0-9_.\- ]+?\.[a-zA-Z0-9]{2,5})\s*\(\s*(?:p\.?|page)\s*(\d+)\s*\)/gi;

function citationKey(source: string, page: number | string): string {
  return `${source.trim().toLowerCase()}::${String(page).trim().toLowerCase()}`;
}

/**
 * Replaces full inline citations (e.g. [Document: foo.pdf | Page: 4]) with
 * numbered references ([1], [2], ...), assigns the same number to identical
 * (document, page) citations, and returns deduplicated uniqueSources in order.
 */
export function formatNumberedCitations<T extends CitedChunk>(
  text: string,
  sources: T[] = [],
): NumberedCitationResult<T> {
  const sourceByKey = new Map<string, T>();
  for (const s of sources) {
    if (!s?.source) continue;
    const key = citationKey(s.source, s.page);
    if (!sourceByKey.has(key)) {
      sourceByKey.set(key, s);
    }
  }

  const numberByKey = new Map<string, number>();
  const uniqueSources: T[] = [];
  const addedKeys = new Set<string>();

  const formattedText = text.replace(
    INLINE_CITATION_REGEX,
    (fullMatch, d1, p1, d2, p2, d3, p3) => {
      const citedSource = (d1 ?? d2 ?? d3 ?? '').trim();
      const citedPage = (p1 ?? p2 ?? p3 ?? '').trim();
      if (!citedSource || !citedPage) {
        return fullMatch;
      }

      const key = citationKey(citedSource, citedPage);
      const matchedSource = sourceByKey.get(key);

      // If validated sources are provided, only number citations present in them
      if (sourceByKey.size > 0 && !matchedSource) {
        return fullMatch;
      }

      let num = numberByKey.get(key);
      if (num === undefined) {
        num = numberByKey.size + 1;
        numberByKey.set(key, num);
        if (matchedSource && !addedKeys.has(key)) {
          addedKeys.add(key);
          uniqueSources.push(matchedSource);
        }
      }
      return `[${num}]`;
    },
  );

  for (const s of sources) {
    if (!s?.source) continue;
    const key = citationKey(s.source, s.page);
    if (!addedKeys.has(key)) {
      addedKeys.add(key);
      uniqueSources.push(s);
    }
  }

  return { formattedText, uniqueSources };
}
