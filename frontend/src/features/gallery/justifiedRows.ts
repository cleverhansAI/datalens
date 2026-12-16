export type JustifiedTile = {
  index: number;
  width: number;
  height: number;
};

export type JustifiedRow = {
  height: number;
  tiles: JustifiedTile[];
};

const MAX_ROW_HEIGHT_RATIO = 1.5;

export function layoutJustifiedRows(
  aspects: readonly number[],
  containerWidth: number,
  targetHeight: number,
  gap: number
): JustifiedRow[] {
  if (aspects.length === 0 || containerWidth <= 0 || targetHeight <= 0) {
    return [];
  }
  const maxHeight = targetHeight * MAX_ROW_HEIGHT_RATIO;
  const rows: JustifiedRow[] = [];
  let start = 0;
  while (start < aspects.length) {
    let aspectSum = 0;
    let end = start;
    while (end < aspects.length) {
      const nextCount = end - start + 1;
      const nextSum = aspectSum + aspectOf(aspects[end]);
      const nextHeight = justifiedHeight(containerWidth, gap, nextCount, nextSum);
      if (nextCount > 1 && nextHeight < targetHeight) {
        const currentHeight = Math.min(justifiedHeight(containerWidth, gap, nextCount - 1, aspectSum), maxHeight);
        const candidateHeight = Math.min(nextHeight, maxHeight);
        if (Math.abs(currentHeight - targetHeight) <= Math.abs(candidateHeight - targetHeight)) {
          break;
        }
      }
      aspectSum = nextSum;
      end += 1;
      if (nextHeight <= targetHeight) {
        break;
      }
    }
    rows.push(
      buildRow(aspects, start, end, aspectSum, containerWidth, gap, targetHeight, maxHeight, end >= aspects.length)
    );
    start = end;
  }
  return rows;
}

function buildRow(
  aspects: readonly number[],
  start: number,
  end: number,
  aspectSum: number,
  containerWidth: number,
  gap: number,
  targetHeight: number,
  maxHeight: number,
  isLast: boolean
): JustifiedRow {
  const count = end - start;
  let height = justifiedHeight(containerWidth, gap, count, aspectSum);
  let fillsWidth = true;
  if (height > maxHeight) {
    // A leftover row stays at the target height. A row closed early, because the
    // next image would make it too short, stops at the cap instead of growing without limit.
    height = isLast ? targetHeight : maxHeight;
    fillsWidth = false;
  }
  const tiles: JustifiedTile[] = [];
  for (let index = start; index < end; index += 1) {
    const aspect = aspectOf(aspects[index]);
    tiles.push({ index, width: height * aspect, height });
  }
  if (fillsWidth && tiles.length > 1) {
    const available = containerWidth - gap * (tiles.length - 1);
    let used = 0;
    for (let index = 0; index < tiles.length - 1; index += 1) {
      used += tiles[index].width;
    }
    tiles[tiles.length - 1].width = Math.max(available - used, 1);
  }
  return { height, tiles };
}

function justifiedHeight(containerWidth: number, gap: number, count: number, aspectSum: number): number {
  const available = Math.max(containerWidth - gap * Math.max(count - 1, 0), 1);
  return available / Math.max(aspectSum, 0.01);
}

function aspectOf(aspect: number): number {
  return Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
}
