// Build a textured static reference from the training keyframes using Apple Object Capture.
// swift scripts/mesh_walkthrough.swift <fit-directory> <output.usdz>
import Foundation
import RealityKit

guard CommandLine.arguments.count == 3 else {
    fatalError("Expected the fit image directory and destination USDZ")
}
guard PhotogrammetrySession.isSupported else {
    fatalError("Object Capture requires a supported Metal device")
}
let images = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let destination = URL(fileURLWithPath: CommandLine.arguments[2])
var configuration = PhotogrammetrySession.Configuration()
configuration.sampleOrdering = .sequential
configuration.featureSensitivity = .high
configuration.isObjectMaskingEnabled = false
let session = try PhotogrammetrySession(input: images, configuration: configuration)
try session.process(requests: [.modelFile(url: destination, detail: .medium), .poses])
processing: for try await event in session.outputs {
    switch event {
    case .requestError(_, let error): throw error
    case .requestComplete(_, .poses(let result)):
        var cameras = [String: [[Float]]]()
        for (id, pose) in result.posesBySample {
            guard let url = result.urlsBySample[id] else { continue }
            let m = pose.transform.matrix
            cameras[url.lastPathComponent] = (0..<4).map { r in (0..<4).map { c in m[c][r] } }
        }
        let data = try JSONSerialization.data(withJSONObject: cameras, options: [.sortedKeys])
        try data.write(to: destination.deletingPathExtension().appendingPathExtension("poses.json"))
    case .processingComplete: break processing
    case .requestComplete: print(event)
    case .invalidSample, .skippedSample: print(event)
    default: break
    }
}
