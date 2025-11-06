"use client";

import { useCallback, useMemo, useState } from "react";
import dynamic from "next/dynamic";
import Papa from "papaparse";
import type { ApexOptions } from "apexcharts";
import {
  FEATURE_NAMES,
  buildFeatureRows,
  normalizeConfig,
  parseCandles,
  scaleFeatures,
} from "@/lib/indicators";
import type { Candle, CandleInput, FeatureConfig, FeatureRow } from "@/lib/types";
import {
  generatePineIndicatorSource,
  generatePineStrategySource,
  trainLogisticModel,
} from "@/lib/ml";

const ApexChart = dynamic(() => import("react-apexcharts"), { ssr: false });

interface ChartDataPoint {
  x: string;
  y: number;
}

interface TrainingState {
  loading: boolean;
  error?: string;
}

const DEFAULT_CONFIG = normalizeConfig();

export default function Home() {
  const [candles, setCandles] = useState<Candle[]>([]);
  const [features, setFeatures] = useState<FeatureRow[]>([]);
  const [config, setConfig] = useState<FeatureConfig>(DEFAULT_CONFIG);
  const [epochs, setEpochs] = useState(220);
  const [learningRate, setLearningRate] = useState(0.01);
  const [trainingState, setTrainingState] = useState<TrainingState>({ loading: false });
  const [indicatorSource, setIndicatorSource] = useState<string>("");
  const [strategySource, setStrategySource] = useState<string>("");
  const [probabilities, setProbabilities] = useState<number[]>([]);
  const [metrics, setMetrics] = useState<{
    accuracy: number;
    precision: number;
    recall: number;
    f1Score: number;
  }>();

  type MixedSeries = { name: string; type: "line"; data: ChartDataPoint[] }[];

  const chartSeries = useMemo<MixedSeries>(() => {
    if (!features.length) return [];
    const priceSeries: ChartDataPoint[] = features.map((row) => ({
      x: row.date,
      y: row.close,
    }));
    const probabilitySeries: ChartDataPoint[] = features.map((row, index) => ({
      x: row.date,
      y: Number(((probabilities[index] ?? 0) * 100).toFixed(2)),
    }));
    return [
      {
        name: "Close",
        type: "line" as const,
        data: priceSeries,
      },
      {
        name: "Buy Probability %",
        type: "line" as const,
        data: probabilitySeries,
      },
    ];
  }, [features, probabilities]);

  const chartOptions = useMemo(
    () =>
      ({
        chart: { height: 420, type: "line" as const, background: "transparent" },
        stroke: { width: [2, 2], curve: "smooth" as const },
        yaxis: [
        {
          title: { text: "Price" },
          labels: { formatter: (value: number) => value.toFixed(0) },
        },
        {
          opposite: true,
          title: { text: "Probability %" },
          labels: { formatter: (value: number) => value.toFixed(0) },
          min: 0,
          max: 100,
        },
      ],
        xaxis: {
          type: "datetime" as const,
        },
        tooltip: { shared: true },
        legend: { position: "top" as const },
        theme: { mode: "light" as const },
      }) satisfies ApexOptions,
    [],
  );

  const loadSampleData = useCallback(async () => {
    const response = await fetch("/data/sample.csv");
    const text = await response.text();
    const parsed = Papa.parse<CandleInput>(text, {
      header: true,
      skipEmptyLines: true,
    });
    const parsedCandles = parseCandles(parsed.data);
    setCandles(parsedCandles);
  }, []);

  const handleFileUpload = useCallback((file: File) => {
    Papa.parse<CandleInput>(file, {
      header: true,
      skipEmptyLines: true,
      complete: (result) => {
        const parsedCandles = parseCandles(result.data);
        setCandles(parsedCandles);
      },
      error: (error) => {
        setTrainingState({ loading: false, error: error.message });
      },
    });
  }, []);

  const handleTrain = useCallback(async () => {
    if (!candles.length) {
      setTrainingState({
        loading: false,
        error: "Please provide OHLCV candles before training.",
      });
      return;
    }

    const dataset = buildFeatureRows(candles, config);
    if (dataset.length < 50) {
      setTrainingState({
        loading: false,
        error: "Not enough clean samples after feature engineering. Upload more data.",
      });
      return;
    }

    setTrainingState({ loading: true });
    try {
      const { featureMatrix, labels, featureMeans, featureStddevs } =
        scaleFeatures(dataset);

      const model = await trainLogisticModel(
        featureMatrix,
        labels,
        featureMeans,
        featureStddevs,
        Array.from(FEATURE_NAMES),
        { epochs, learningRate, batchSize: 32 },
      );

      setFeatures(dataset);
      setProbabilities(model.predictions);
      setMetrics({
        accuracy: model.accuracy,
        precision: model.precision,
        recall: model.recall,
        f1Score: model.f1Score,
      });

      const pineIndicator = generatePineIndicatorSource(
        model.weights,
        model.bias,
        model.featureMeans,
        model.featureStddevs,
        Array.from(FEATURE_NAMES),
        {
          emaShort: config.emaShort,
          emaLong: config.emaLong,
          rsiPeriod: config.rsiPeriod,
          stochasticPeriod: config.stochasticPeriod,
          atrPeriod: config.atrPeriod,
          volumeLookback: config.volumeLookback,
        },
      );

      const pineStrategy = generatePineStrategySource(pineIndicator);

      setIndicatorSource(pineIndicator);
      setStrategySource(pineStrategy);
      setTrainingState({ loading: false });
    } catch (error) {
      setTrainingState({
        loading: false,
        error: error instanceof Error ? error.message : "Training failed unexpectedly.",
      });
    }
  }, [candles, config, epochs, learningRate]);

  const handleConfigChange = useCallback(
    (name: keyof FeatureConfig, value: number) => {
      setConfig((prev) => ({ ...prev, [name]: value }));
    },
    [],
  );

  return (
    <div className="min-h-screen bg-slate-950 text-slate-50">
      <header className="border-b border-white/10 bg-slate-950/70 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-6 py-8 md:flex-row md:items-center md:justify-between">
          <div>
            <p className="text-sm uppercase tracking-[0.4em] text-emerald-400">
              Machine Learning for TradingView
            </p>
            <h1 className="text-3xl font-semibold md:text-4xl">
              Agentic Alpha Designer: ML-Powered Indicator & Strategy
            </h1>
            <p className="mt-3 max-w-2xl text-sm text-slate-300">
              Upload OHLCV candles, tune the feature recipe, and auto-generate a Pine Script
              indicator and strategy driven by a logistic model trained on your data.
            </p>
          </div>
          <button
            onClick={loadSampleData}
            className="inline-flex items-center gap-2 rounded-full border border-emerald-500/60 px-4 py-2 text-sm text-emerald-300 transition hover:bg-emerald-500/20"
          >
            Use Sample Dataset
          </button>
        </div>
      </header>

      <main className="mx-auto flex max-w-6xl flex-col gap-10 px-6 py-10">
        <section className="grid gap-6 lg:grid-cols-[1.1fr_0.9fr]">
          <div className="rounded-3xl border border-white/10 bg-slate-900/70 p-6 shadow-xl shadow-emerald-500/5">
            <h2 className="text-lg font-semibold text-white">
              1. Upload or Drag & Drop OHLCV data (CSV)
            </h2>
            <p className="mt-2 text-sm text-slate-300">
              Expected columns: <code className="text-emerald-300">date, open, high, low, close, volume</code>
            </p>
            <label
              htmlFor="file-upload"
              className="mt-4 flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-emerald-400/60 bg-slate-950/60 p-8 text-center transition hover:border-emerald-400 hover:bg-slate-900/60"
            >
              <span className="text-sm font-medium text-emerald-300">
                Drop your CSV here or click to browse
              </span>
              <span className="mt-2 text-xs text-slate-400">
                Data never leaves your browser
              </span>
              <input
                id="file-upload"
                type="file"
                accept=".csv"
                className="hidden"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) handleFileUpload(file);
                }}
              />
            </label>
            <div className="mt-4 text-xs text-slate-300">
              Loaded candles:{" "}
              <span className="font-semibold text-emerald-300">{candles.length}</span>
            </div>
          </div>

          <div className="rounded-3xl border border-white/10 bg-slate-900/70 p-6 shadow-xl shadow-emerald-500/5">
            <h2 className="text-lg font-semibold text-white">2. Feature Designer</h2>
            <div className="mt-4 grid grid-cols-2 gap-4 text-sm">
              {(
                [
                  ["emaShort", "EMA Fast", 3, 30],
                  ["emaLong", "EMA Slow", 10, 60],
                  ["rsiPeriod", "RSI Period", 7, 30],
                  ["stochasticPeriod", "Stochastic Period", 7, 30],
                  ["atrPeriod", "ATR Period", 5, 40],
                  ["volumeLookback", "Volume Lookback", 10, 60],
                  ["targetHorizon", "Target Horizon", 1, 10],
                ] as [keyof FeatureConfig, string, number, number][]
              ).map(([key, label, min, max]) => (
                <label key={key} className="flex flex-col gap-1">
                  <span className="text-slate-200">{label}</span>
                  <input
                    type="number"
                    min={min}
                    max={max}
                    value={config[key]}
                    onChange={(event) =>
                      handleConfigChange(key, Number(event.target.value))
                    }
                    className="rounded-xl border border-white/10 bg-slate-950/60 px-3 py-2 text-sm focus:border-emerald-400 focus:outline-none"
                  />
                </label>
              ))}
              <label className="flex flex-col gap-1">
                <span className="text-slate-200">Expected Upside (Target Threshold)</span>
                <input
                  type="number"
                  step="0.001"
                  value={config.targetThreshold}
                  onChange={(event) =>
                    handleConfigChange("targetThreshold", Number(event.target.value))
                  }
                  className="rounded-xl border border-white/10 bg-slate-950/60 px-3 py-2 text-sm focus:border-emerald-400 focus:outline-none"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-slate-200">Training Epochs</span>
                <input
                  type="number"
                  min={50}
                  max={500}
                  value={epochs}
                  onChange={(event) => setEpochs(Number(event.target.value))}
                  className="rounded-xl border border-white/10 bg-slate-950/60 px-3 py-2 text-sm focus:border-emerald-400 focus:outline-none"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-slate-200">Learning Rate</span>
                <input
                  type="number"
                  step="0.001"
                  min={0.001}
                  max={0.1}
                  value={learningRate}
                  onChange={(event) => setLearningRate(Number(event.target.value))}
                  className="rounded-xl border border-white/10 bg-slate-950/60 px-3 py-2 text-sm focus:border-emerald-400 focus:outline-none"
                />
              </label>
            </div>
            <button
              onClick={handleTrain}
              className="mt-6 w-full rounded-full bg-emerald-500/80 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-70"
              disabled={trainingState.loading}
            >
              {trainingState.loading ? "Training Model..." : "Train & Generate Pine Script"}
            </button>
            {trainingState.error && (
              <p className="mt-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                {trainingState.error}
              </p>
            )}
          </div>
        </section>

        {metrics && (
          <section className="grid gap-6 lg:grid-cols-3">
            {(
              [
                ["Accuracy", metrics.accuracy],
                ["Precision", metrics.precision],
                ["Recall", metrics.recall],
                ["F1 Score", metrics.f1Score],
              ] as const
            ).map(([label, value]) => (
              <div
                key={label}
                className="rounded-3xl border border-white/10 bg-slate-900/70 p-6 text-center shadow-lg shadow-emerald-500/10"
              >
                <p className="text-sm uppercase tracking-widest text-slate-400">{label}</p>
                <p className="mt-2 text-3xl font-semibold text-white">
                  {(value * 100).toFixed(2)}%
                </p>
              </div>
            ))}
          </section>
        )}

        {chartSeries.length > 0 && (
          <section className="rounded-3xl border border-white/10 bg-slate-900/70 p-6 shadow-xl shadow-emerald-500/10">
            <h2 className="mb-4 text-lg font-semibold text-white">
              Model Alignment vs. Price
            </h2>
            <ApexChart options={chartOptions} series={chartSeries} height={420} />
          </section>
        )}

        {indicatorSource && (
          <section className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-3xl border border-white/10 bg-slate-900/70 p-6 shadow-xl shadow-emerald-500/10">
              <h2 className="text-lg font-semibold text-emerald-300">
                Pine Script Indicator
              </h2>
              <p className="mt-2 text-xs text-slate-300">
                Copy and paste directly into TradingView Pine Editor to visualize real-time
                probabilities and execution signals.
              </p>
              <pre className="mt-4 max-h-[420px] overflow-auto rounded-2xl border border-white/10 bg-slate-950/80 p-4 text-xs text-emerald-200">
                <code>{indicatorSource}</code>
              </pre>
            </div>
            <div className="rounded-3xl border border-white/10 bg-slate-900/70 p-6 shadow-xl shadow-emerald-500/10">
              <h2 className="text-lg font-semibold text-emerald-300">
                Pine Script Strategy
              </h2>
              <p className="mt-2 text-xs text-slate-300">
                Strategy version uses the same probability stream to drive backtests with
                25% equity sizing.
              </p>
              <pre className="mt-4 max-h-[420px] overflow-auto rounded-2xl border border-white/10 bg-slate-950/80 p-4 text-xs text-emerald-200">
                <code>{strategySource}</code>
              </pre>
            </div>
          </section>
        )}

        {features.length > 0 && (
          <section className="rounded-3xl border border-white/10 bg-slate-900/70 p-6 shadow-lg shadow-emerald-500/10">
            <h2 className="text-lg font-semibold text-white">
              Latest Feature Snapshot
            </h2>
            <div className="mt-4 grid gap-4 text-xs text-slate-300 md:grid-cols-3">
              {features.slice(-6).map((row, index) => (
                <div
                  key={`${row.date}-${index}`}
                  className="rounded-2xl border border-white/5 bg-slate-950/60 p-4"
                >
                  <p className="text-emerald-300">{row.date}</p>
                  <p className="mt-2 text-slate-200">Close: {row.close.toFixed(2)}</p>
                  <p>EMA Δ: {(row.emaShort - row.emaLong).toFixed(2)}</p>
                  <p>RSI: {row.rsi.toFixed(1)}</p>
                  <p>Stoch %K: {row.stochastic.toFixed(1)}</p>
                  <p>ATR%: {(row.atrPct * 100).toFixed(2)}%</p>
                  <p>Volume Z: {row.volumeZScore.toFixed(2)}</p>
                  <p className="mt-2 text-emerald-300">
                    ML Probability: {((probabilities.slice(-6)[index] ?? 0) * 100).toFixed(2)}%
                  </p>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
