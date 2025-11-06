export type NumericString = string | number;

export interface CandleInput {
  date: string;
  open: NumericString;
  high: NumericString;
  low: NumericString;
  close: NumericString;
  volume: NumericString;
}

export interface Candle {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface FeatureRow extends Candle {
  emaShort: number;
  emaLong: number;
  rsi: number;
  stochastic: number;
  atr: number;
  atrPct: number;
  volumeZScore: number;
  futureReturn: number;
  label: number;
}

export interface FeatureConfig {
  emaShort: number;
  emaLong: number;
  rsiPeriod: number;
  stochasticPeriod: number;
  atrPeriod: number;
  targetHorizon: number;
  targetThreshold: number;
  volumeLookback: number;
}

export interface TrainingResult {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  predictions: number[];
  labels: number[];
  weights: number[];
  bias: number;
  featureMeans: number[];
  featureStddevs: number[];
  featureNames: string[];
}
