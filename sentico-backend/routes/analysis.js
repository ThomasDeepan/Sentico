// Map to: POST http://localhost:5000/api/v1/analysis/checkin

const express = require("express");
const router = express.Router();
const multer = require("multer");
const { analyzeUserCheckIn } = require("../controllers/analysis");

// Configure Multer storage engine on your ThinkBook disk
const upload = multer({ dest: "uploads/" }); // Creates a temporary folder called 'uploads'

// Route now uses upload.single('video') middleware to parse the file field
router.post("/checkin", upload.single("video"), analyzeUserCheckIn);

module.exports = router;
