// Deploys ConsentLedger and writes the address + ABI to ../deployments/<network>.json,
// where the gateway picks it up (and serves it to the frontend).
const fs = require("fs");
const path = require("path");
const hre = require("hardhat");

// Local demo accounts (indexes into the accounts `npx hardhat node` prints).
const GATEWAY_ACCOUNT_INDEX = 9;

async function main() {
  const signers = await hre.ethers.getSigners();
  const deployer = signers[0];

  // On a real network set GATEWAY_ADDRESS; locally the gateway uses account #9.
  const isLocal = ["localhost", "hardhat"].includes(hre.network.name);
  if (!isLocal && !process.env.GATEWAY_ADDRESS) {
    throw new Error("Set GATEWAY_ADDRESS in blockchain/.env before deploying to a public network");
  }
  const gatewayAddress = process.env.GATEWAY_ADDRESS || signers[GATEWAY_ACCOUNT_INDEX].address;

  const Ledger = await hre.ethers.getContractFactory("ConsentLedger");
  const ledger = await Ledger.deploy(gatewayAddress);
  await ledger.waitForDeployment();

  const address = await ledger.getAddress();
  const deployReceipt = await ledger.deploymentTransaction().wait();
  const { chainId } = await hre.ethers.provider.getNetwork();
  const artifact = await hre.artifacts.readArtifact("ConsentLedger");

  const out = {
    network: hre.network.name,
    chainId: Number(chainId),
    address,
    gateway: gatewayAddress,
    deployer: deployer.address,
    deployBlock: deployReceipt.blockNumber,
    deployedAt: new Date().toISOString(),
    abi: artifact.abi,
  };

  const dir = path.join(__dirname, "..", "..", "deployments");
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, `${hre.network.name}.json`);
  fs.writeFileSync(file, JSON.stringify(out, null, 2));

  console.log(`ConsentLedger deployed to ${address} on ${hre.network.name} (chain ${chainId})`);
  console.log(`Gateway address: ${gatewayAddress}`);
  console.log(`Deployment written to ${file}`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
