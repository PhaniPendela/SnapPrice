import React from "react";
import { createRoot } from "react-dom/client";
import PriceEstimator from "./PriceCard.jsx";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <PriceEstimator />
  </React.StrictMode>
);
