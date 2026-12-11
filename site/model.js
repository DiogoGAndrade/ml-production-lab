// Inference with an exported copy of the gradient boosting trees.
// Checked against scikit-learn by tests/test_site.py.
(function (root) {
  "use strict";

  function vector(model, reading) {
    const oneHot = model.type_categories.map((t) => (reading.type === t ? 1 : 0));
    return oneHot.concat(model.numeric_features.map((name) => reading[name]));
  }

  function predict(model, reading) {
    const x = vector(model, reading);
    let raw = model.baseline;
    for (const tree of model.trees) {
      let i = 0;
      while (tree[i].length > 1) {
        const [feature, threshold, left, right] = tree[i];
        i = x[feature] <= threshold ? left : right;
      }
      raw += tree[i][0];
    }
    return 1 / (1 + Math.exp(-raw));
  }

  function outsideTraining(model, reading) {
    return model.numeric_features.filter((name) => {
      const range = model.training_ranges[name];
      return reading[name] < range.min || reading[name] > range.max;
    });
  }

  const api = { predict, outsideTraining };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.MLPLModel = api;
})(this);
