// Off-chain storage for encrypted payloads, addressed by IPFS CID.
//
//   embedded (default)  UnixFS blocks in an on-disk IPFS blockstore (data/ipfs-blocks).
//                       Produces real IPFS CIDs but does not join the IPFS network.
//   kubo                A real IPFS node via its HTTP RPC API (set IPFS_API_URL).
import path from "node:path";
import { unixfs } from "@helia/unixfs";
import { FsBlockstore } from "blockstore-fs";
import { CID } from "multiformats/cid";

async function embeddedStore(dataDir) {
  const blockstore = new FsBlockstore(path.join(dataDir, "ipfs-blocks"));
  await blockstore.open();
  const fs = unixfs({ blockstore });
  return {
    mode: "embedded",
    async add(bytes) {
      return (await fs.addBytes(bytes)).toString();
    },
    async cat(cid) {
      const chunks = [];
      for await (const chunk of fs.cat(CID.parse(cid), { offline: true })) chunks.push(chunk);
      return Buffer.concat(chunks);
    },
  };
}

function kuboStore(apiUrl) {
  return {
    mode: "kubo",
    async add(bytes) {
      const form = new FormData();
      form.append("file", new Blob([bytes]), "payload.bin");
      const res = await fetch(`${apiUrl}/api/v0/add?cid-version=1&pin=true`, { method: "POST", body: form });
      if (!res.ok) throw new Error(`IPFS add failed: ${res.status} ${await res.text()}`);
      return (await res.json()).Hash;
    },
    async cat(cid) {
      const res = await fetch(`${apiUrl}/api/v0/cat?arg=${encodeURIComponent(cid)}`, { method: "POST" });
      if (!res.ok) throw new Error(`IPFS cat failed: ${res.status} ${await res.text()}`);
      return Buffer.from(await res.arrayBuffer());
    },
  };
}

export async function createStore({ ipfsApiUrl, dataDir }) {
  return ipfsApiUrl ? kuboStore(ipfsApiUrl) : embeddedStore(dataDir);
}
