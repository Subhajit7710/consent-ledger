require("@nomicfoundation/hardhat-toolbox");
require("dotenv").config({ quiet: true });

const { SEPOLIA_RPC_URL, DEPLOYER_PRIVATE_KEY } = process.env;

// A real chain produces blocks continuously, which is what makes time-based expiry visible
// to read calls. A local Hardhat node only mines when a transaction arrives, so when run as
// `hardhat node` it is also told to mine an empty block every 5 seconds.
const runningNode = process.argv.includes("node");

/** @type import('hardhat/config').HardhatUserConfig */
module.exports = {
  solidity: {
    version: "0.8.26",
    settings: {
      optimizer: { enabled: true, runs: 200 },
      // The Consent struct is large; the IR pipeline avoids "stack too deep".
      viaIR: true,
    },
  },
  networks: {
    hardhat: runningNode ? { mining: { auto: true, interval: 5000 } } : {},
    // Local chain started with `npx hardhat node`
    localhost: {
      url: "http://127.0.0.1:8545",
    },
    // Optional public testnet: set both variables in blockchain/.env to enable it
    ...(SEPOLIA_RPC_URL && DEPLOYER_PRIVATE_KEY
      ? { sepolia: { url: SEPOLIA_RPC_URL, accounts: [DEPLOYER_PRIVATE_KEY] } }
      : {}),
  },
  // `npm run gas` prints gas used per contract function
  gasReporter: {
    enabled: process.env.REPORT_GAS === "true",
  },
};
