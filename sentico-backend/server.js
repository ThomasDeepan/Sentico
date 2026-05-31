const express = require("express");
const cors = require("cors");
require("dotenv").config();
const connectDB = require("./config/db");

// Instantiate App
const app = express();

// Run Database Connection
connectDB();

// Global Middlewares
app.use(cors());
app.use(express.json()); // Allows parsing of raw JSON request bodies

// Route Bindings
app.use("/api/v1/analysis", require("./routes/analysis"));

// Root Health Check Route
app.get("/", (req, res) => res.send("Sentico Express API operational."));

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`[ACTIVE] Server running in development mode on port ${PORT}`);
});
