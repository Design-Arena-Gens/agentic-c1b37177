import { ATR, EMA, RSI, Stochastic } from "technicalindicators";
import type {
  Candle,
  CandleInput,
  FeatureConfig,
  FeatureRow,
} from "./types";

const DEFAULT_CONFIG: FeatureConfig = {
  emaShort: 8,
  emaLong: 21,
  rsiPeriod: 14,
  stochasticPeriod: 14,
  atrPeriod: 14,
  targetHorizon: 3,
  targetThreshold: 0.004,
  volumeLookback: 20,
};

export const FEATURE_NAMES = [
  "ema_diff",
  "rsi",
  "stochastic",
  "atr",
  "atr_pct",
  "volume_z",
] as const;

export function normalizeConfig(config?: Partial<FeatureConfig>): FeatureConfig {
  return { ...DEFAULT_CONFIG, ...(config ?? {}) };
}

export function parseCandles(rows: CandleInput[]): Candle[] {
  return rows
    .map((row) => ({
      date: row.date,
      open: Number(row.open),
      high: Number(row.high),
      low: Number(row.low),
      close: Number(row.close),
      volume: Number(row.volume),
    }))
    .filter(
      (row) =>
        Number.isFinite(row.open) &&
        Number.isFinite(row.high) &&
        Number.isFinite(row.low) &&
        Number.isFinite(row.close) &&
        Number.isFinite(row.volume),
    )
    .sort((a, b) => new Date(a.date).getTime() - new Date(b.date).getTime());
}

function fillSeries(values: number[], offset: number): number[] {
  const series = Array(values.length + offset).fill(Number.NaN);
  for (let i = 0; i < values.length; i += 1) {
    series[i + offset] = values[i];
  }
  return series;
}

function rollingStats(values: number[], period: number): {
  mean: number[];
  stddev: number[];
} {
  const mean = Array(values.length).fill(Number.NaN);
  const stddev = Array(values.length).fill(Number.NaN);
  for (let i = period - 1; i < values.length; i += 1) {
    const slice = values.slice(i - period + 1, i + 1);
    const avg = slice.reduce((acc, value) => acc + value, 0) / slice.length;
    const variance =
      slice.reduce((acc, value) => acc + (value - avg) ** 2, 0) /
      Math.max(1, slice.length - 1);
    mean[i] = avg;
    stddev[i] = Math.sqrt(variance) || 1;
  }
  return { mean, stddev };
}

export function buildFeatureRows(
  candles: Candle[],
  partialConfig?: Partial<FeatureConfig>,
): FeatureRow[] {
  const config = normalizeConfig(partialConfig);
  if (candles.length < config.emaLong + config.targetHorizon + 1) {
    return [];
  }

  const closes = candles.map((c) => c.close);
  const highs = candles.map((c) => c.high);
  const lows = candles.map((c) => c.low);
  const volumes = candles.map((c) => c.volume);

  const emaShortSeries = fillSeries(
    EMA.calculate({ period: config.emaShort, values: closes }),
    config.emaShort - 1,
  );

  const emaLongSeries = fillSeries(
    EMA.calculate({ period: config.emaLong, values: closes }),
    config.emaLong - 1,
  );

  const rsiSeries = fillSeries(
    RSI.calculate({ period: config.rsiPeriod, values: closes }),
    config.rsiPeriod,
  );

  const stochasticSeries = fillSeries(
    Stochastic.calculate({
      period: config.stochasticPeriod,
      high: highs,
      low: lows,
      close: closes,
      signalPeriod: 3,
    }).map((row) => row.k),
    config.stochasticPeriod - 1,
  );

  const atrSeries = fillSeries(
    ATR.calculate({
      period: config.atrPeriod,
      high: highs,
      low: lows,
      close: closes,
    }),
    config.atrPeriod,
  );

  const { mean: volumeMeans, stddev: volumeStddevs } = rollingStats(
    volumes,
    config.volumeLookback,
  );

  const rows: FeatureRow[] = [];
  const minIndex = Math.max(
    config.emaLong,
    config.rsiPeriod,
    config.stochasticPeriod,
    config.atrPeriod,
    config.volumeLookback,
  );

  for (let i = minIndex; i < candles.length - config.targetHorizon; i += 1) {
    const futureClose = candles[i + config.targetHorizon]?.close;
    if (!Number.isFinite(futureClose)) continue;

    const emaShort = emaShortSeries[i];
    const emaLong = emaLongSeries[i];
    const rsi = rsiSeries[i];
    const stochastic = stochasticSeries[i];
    const atr = atrSeries[i];
    const atrPct = Number.isFinite(atr) ? atr / candles[i].close : Number.NaN;
    const volMean = volumeMeans[i];
    const volStd = volumeStddevs[i];
    const volumeZScore =
      Number.isFinite(volMean) && Number.isFinite(volStd) && volStd !== 0
        ? (candles[i].volume - volMean) / volStd
        : Number.NaN;

    if (
      !Number.isFinite(emaShort) ||
      !Number.isFinite(emaLong) ||
      !Number.isFinite(rsi) ||
      !Number.isFinite(stochastic) ||
      !Number.isFinite(atr) ||
      !Number.isFinite(atrPct) ||
      !Number.isFinite(volumeZScore)
    ) {
      continue;
    }

    const candle = candles[i];
    const futureReturn = (futureClose - candle.close) / candle.close;
    const label = futureReturn >= config.targetThreshold ? 1 : 0;

    rows.push({
      ...candle,
      emaShort,
      emaLong,
      rsi,
      stochastic,
      atr,
      atrPct,
      volumeZScore,
      futureReturn,
      label,
    });
  }

  return rows;
}

export function scaleFeatures(dataset: FeatureRow[]): {
  featureMatrix: number[][];
  labels: number[];
  featureMeans: number[];
  featureStddevs: number[];
} {
  if (!dataset.length) {
    return { featureMatrix: [], labels: [], featureMeans: [], featureStddevs: [] };
  }

  const raw = dataset.map((row) => [
    row.emaShort - row.emaLong,
    row.rsi,
    row.stochastic,
    row.atr,
    row.atrPct,
    row.volumeZScore,
  ]);

  const labels = dataset.map((row) => row.label);
  const featureCount = raw[0].length;
  const featureMeans = Array(featureCount).fill(0);
  const featureStddevs = Array(featureCount).fill(0);

  for (let c = 0; c < featureCount; c += 1) {
    const column = raw.map((row) => row[c]);
    const mean = column.reduce((acc, value) => acc + value, 0) / column.length;
    const variance =
      column.reduce((acc, value) => acc + (value - mean) ** 2, 0) /
      Math.max(1, column.length - 1);
    featureMeans[c] = mean;
    featureStddevs[c] = Math.sqrt(variance) || 1;
  }

  const featureMatrix = raw.map((row) =>
    row.map((value, index) => (value - featureMeans[index]) / featureStddevs[index]),
  );

  return { featureMatrix, labels, featureMeans, featureStddevs };
}

