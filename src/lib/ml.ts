import type { TrainingResult } from "./types";

export interface TrainingParams {
  epochs?: number;
  learningRate?: number;
  batchSize?: number;
  threshold?: number;
}

const DEFAULT_PARAMS: Required<TrainingParams> = {
  epochs: 220,
  learningRate: 0.01,
  batchSize: 32,
  threshold: 0.5,
};

function computeMetrics(
  labels: number[],
  probabilities: number[],
  threshold: number,
) {
  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;

  for (let i = 0; i < labels.length; i += 1) {
    const actual = labels[i];
    const predicted = probabilities[i] >= threshold ? 1 : 0;
    if (actual === 1 && predicted === 1) tp += 1;
    else if (actual === 0 && predicted === 0) tn += 1;
    else if (actual === 0 && predicted === 1) fp += 1;
    else fn += 1;
  }

  const accuracy = (tp + tn) / Math.max(1, labels.length);
  const precision = tp / Math.max(1, tp + fp);
  const recall = tp / Math.max(1, tp + fn);
  const f1Score =
    precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);

  return { accuracy, precision, recall, f1Score };
}

export async function trainLogisticModel(
  featureMatrix: number[][],
  labels: number[],
  featureMeans: number[],
  featureStddevs: number[],
  featureNames: string[],
  params?: TrainingParams,
): Promise<TrainingResult> {
  if (!featureMatrix.length) {
    throw new Error("Dataset must contain at least one training sample.");
  }

  const { epochs, learningRate, batchSize, threshold } = {
    ...DEFAULT_PARAMS,
    ...(params ?? {}),
  };

  const tf = await import("@tensorflow/tfjs");
  await tf.ready();

  const xs = tf.tensor2d(featureMatrix);
  const ys = tf.tensor2d(labels, [labels.length, 1]);

  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      units: 1,
      inputShape: [featureMatrix[0].length],
      activation: "sigmoid",
      kernelInitializer: "glorotUniform",
      biasInitializer: "zeros",
    }),
  );

  model.compile({
    optimizer: tf.train.adam(learningRate),
    loss: "binaryCrossentropy",
    metrics: ["accuracy"],
  });

  await model.fit(xs, ys, {
    epochs,
    batchSize,
    shuffle: true,
    verbose: 0,
  });

  const predictionTensor = model.predict(xs) as import("@tensorflow/tfjs").Tensor;
  const predictions = Array.from(await predictionTensor.data());
  predictionTensor.dispose();

  const { accuracy, precision, recall, f1Score } = computeMetrics(
    labels,
    predictions,
    threshold,
  );

  const [kernel, biasTensor] = model.layers[0].getWeights();
  const weights = Array.from(await kernel.data());
  const bias = (await biasTensor.data())[0] ?? 0;

  tf.dispose([xs, ys, kernel, biasTensor]);
  model.dispose();

  return {
    accuracy,
    precision,
    recall,
    f1Score,
    predictions,
    labels,
    weights,
    bias,
    featureMeans,
    featureStddevs,
    featureNames,
  };
}

export function computeSignal(
  weights: number[],
  bias: number,
  features: number[],
): number {
  const z = weights.reduce((acc, weight, index) => acc + weight * features[index], bias);
  const probability = 1 / (1 + Math.exp(-z));
  return probability;
}

export function generatePineIndicatorSource(
  weights: number[],
  bias: number,
  featureMeans: number[],
  featureStddevs: number[],
  featureNames: string[],
  config: Record<string, number | string>,
): string {
  const formatArray = (values: number[]) =>
    `[${values.map((value) => value.toFixed(6)).join(", ")}]`;

  const featureComputations = featureNames.map((name, index) => {
    switch (name) {
      case "ema_diff":
        return `feature_${index} = ta.ema(close, ${config.emaShort}) - ta.ema(close, ${config.emaLong})`;
      case "rsi":
        return `feature_${index} = ta.rsi(close, ${config.rsiPeriod})`;
      case "stochastic":
        return `feature_${index} = ta.stoch(close, high, low, ${config.stochasticPeriod})`;
      case "atr":
        return `feature_${index} = ta.atr(${config.atrPeriod})`;
      case "atr_pct":
        return `feature_${index} = nz(feature_${featureNames.indexOf("atr")} / close, 0)`;
      case "volume_z":
        return `feature_${index} = nz((volume - ta.sma(volume, ${config.volumeLookback})) / ta.stdev(volume, ${config.volumeLookback}), 0)`;
      default:
        return `feature_${index} = 0.0`;
    }
  });

  const normalizedAssignments = featureNames.map(
    (_name, index) =>
      `norm_${index} = nz((feature_${index} - ${featureMeans[index].toFixed(6)}) / ${featureStddevs[index].toFixed(6)}, 0)`,
  );

  const projection = weights
    .map((weight, index) => `${weight.toFixed(6)} * norm_${index}`)
    .join(" + ");

  return `//@version=5
indicator("AI Adaptive Momentum Indicator", overlay=true, max_labels_count=500)

// === model parameters (auto-generated) ===
var float[] weights = ${formatArray(weights)}
var float bias = ${bias.toFixed(6)}
var float[] feature_means = ${formatArray(featureMeans)}
var float[] feature_stddevs = ${formatArray(featureStddevs)}

${featureComputations.join("\n")}
${normalizedAssignments.join("\n")}

probability = 1 / (1 + math.exp(-(bias + ${projection})))
longSignal = ta.crossover(probability, 0.55)
shortSignal = ta.crossunder(probability, 0.45)

plot(probability, title="Buy Probability", color=color.new(color.teal, 0))
plot(0.5, title="Baseline", color=color.new(color.gray, 70), linewidth=1, style=plot.style_line)
plotshape(longSignal, title="Long", location=location.belowbar, color=color.new(color.green, 0), style=shape.labelup, text="AI LONG")
plotshape(shortSignal, title="Short", location=location.abovebar, color=color.new(color.red, 0), style=shape.labeldown, text="AI SHORT")
`;
}

export function generatePineStrategySource(indicatorSource: string): string {
  const body = indicatorSource.replace(
    /^indicator\("AI Adaptive Momentum Indicator"[\s\S]*?\n/,
    'strategy("AI Adaptive Momentum Strategy", overlay=true, default_qty_type=strategy.percent_of_equity, default_qty_value=25)\n',
  );

  return `${body}
if longSignal
    strategy.entry("AI Long", strategy.long)

if shortSignal
    strategy.entry("AI Short", strategy.short)

strategy.close("AI Long", when=shortSignal)
strategy.close("AI Short", when=longSignal)
`;
}
