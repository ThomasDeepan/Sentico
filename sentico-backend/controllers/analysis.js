const axios = require("axios");
const FormData = require("form-data");
const fs = require("fs");
const Report = require("../models/Report");

exports.analyzeUserCheckIn = async (req, res) => {
  try {
    const { userId, journalText } = req.body;
    const videoFile = req.file; // Caught cleanly by Multer middleware

    if (!videoFile) {
      return res
        .status(400)
        .json({ success: false, error: "A video check-in file is required." });
    }

    // 1. Instantiating a new multi-part stream payload for FastAPI
    const pythonPayload = new FormData();

    // Append the text string
    pythonPayload.append("journal_text", journalText || "");

    // Append the raw video file buffer streaming directly from memory/disk
    pythonPayload.append("video", fs.createReadStream(videoFile.path), {
      filename: videoFile.originalname,
      contentType: videoFile.mimetype,
    });

    console.log(
      `[FORWARDING TRI-MODAL PAYLOAD] Routing media packets to Python Core...`,
    );

    // 2. Transmit data to FastAPI with the correct Multipart headers
    const aiEngineResponse = await axios.post(
      "http://127.0.0.1:8000/api/v1/predict-live-emotion",
      pythonPayload,
      {
        headers: {
          ...pythonPayload.getHeaders(), // Essential: appends dynamic boundary markers
        },
        maxContentLength: Infinity,
        maxBodyLength: Infinity,
      },
    );

    const prediction = aiEngineResponse.data.prediction;

    // 3. Document persistence to MongoDB Atlas / Local cluster
    const newReport = await Report.create({
      userId: userId || "anonymous_user",
      journalText: journalText || "",
      uploadedVideoMeta: {
        originalName: videoFile.originalname,
        mimeType: videoFile.mimetype,
        sizeInBytes: videoFile.size,
      },
      aiPrediction: {
        label: prediction.label,
        classId: prediction.class_id,
        metrics: {
          distressRisk: prediction.confidence_metrics.distress_risk,
          emotionalStability: prediction.confidence_metrics.emotional_stability,
        },
      },
    });

    // 4. Clean up the uploaded file from your server storage safely
    fs.unlinkSync(videoFile.path);

    // Send response document straight back to React
    return res.status(201).json({ success: true, data: newReport });
  } catch (error) {
    // Clean up uploaded file if a processing crash occurs mid-transit
    if (req.file && fs.existsSync(req.file.path)) {
      fs.unlinkSync(req.file.path);
    }

    console.error(`[MERN INTEGRATION CRASH]: ${error.message}`);
    return res.status(500).json({
      success: false,
      error: "Tri-modal pipeline processing failure.",
    });
  }
};
