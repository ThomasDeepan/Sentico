const mongoose = require("mongoose");

const ReportSchema = new mongoose.Schema({
  userId: {
    type: String,
    required: true,
  },
  journalText: {
    type: String,
    default: "",
  },
  uploadedVideoMeta: {
    originalName: { type: String },
    mimeType: { type: String },
    sizeInBytes: { type: Number },
  },
  aiPrediction: {
    label: { type: String, required: true }, // e.g., "Stable/Neutral Mood"
    classId: { type: Number, required: true }, // 0 or 1
    metrics: {
      distressRisk: { type: Number },
      emotionalStability: { type: Number },
    },
  },
  createdAt: {
    type: Date,
    default: Date.now,
  },
});

module.exports = mongoose.model("Report", ReportSchema);
