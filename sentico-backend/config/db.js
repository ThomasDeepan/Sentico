const mongoose = require("mongoose");

const connectDB = async () => {
  try {
    const conn = await mongoose.connect(process.env.MONGO_URI);
    console.log(`[SUCCESS] MongoDB Connected: ${conn.connection.host}`);
  } catch (error) {
    console.error(`[ERROR] Database connection failed: ${error.message}`);
    process.exit(1); // Stop the server execution immediately
  }
};

module.exports = connectDB;
